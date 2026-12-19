"""Orchestrator: a fixed state machine. Models fill in steps, they never choose steps."""
from __future__ import annotations

import uuid
from collections import Counter, defaultdict

import numpy as np

from .backends.base import build_embedder, build_proposers, build_verifier
from .config import OrgConfig
from .cvat_adapter import AnnotationAdapter
from .geometry import (box_from_mask, clean_mask, crop_with_margin, mask_iou, mask_nms,
                       outline_mask, passes_priors)
from .memory import Retriever, add_exemplar_from_shape, categorize_corrections, mine_draft_rules
from .router import route
from .storage import Store
from .types import Candidate, Verdict, VerifyRequest


class Harness:
    def __init__(self, cfg: OrgConfig, store: Store, proposers=None, verifier=None, embedder=None):
        self.cfg, self.store = cfg, store
        self.proposers = proposers or build_proposers(cfg)
        self.verifier = verifier or build_verifier(cfg)
        self.embedder = embedder or build_embedder(cfg)
        self.retriever = Retriever(cfg, store, self.embedder)
        self.stats: Counter = Counter()
        self.scope: set | None = None
        for g in cfg.guideline_seeds:           # seed guidelines once per empty database
            if not store.list_guidelines():
                store.add_guideline(status="approved", source="seed", approved_by="config", **g)

    # ---- stages 1-5 for one frame
    def process_frame(self, image: np.ndarray, frame_index: int = 0) -> list[Candidate]:
        cands: list[Candidate] = []
        for p in self.proposers:                                            # 1 propose
            for r in p.propose(image, frame_index):
                if r.label not in self.cfg.class_names():
                    self.stats["unknown_label"] += 1
                    continue
                if self.scope and r.label not in self.scope:           # agent-requested class scope
                    self.stats["out_of_scope"] += 1
                    continue
                spec = self.cfg.spec(r.label)
                if r.score < spec.min_score:
                    self.stats["below_min_score"] += 1
                    continue
                m = clean_mask(r.mask, spec.min_area)                       # 2 clean
                box = box_from_mask(m)                                      #   box from mask
                ok, why = passes_priors(box, image.shape, spec)
                if not ok:
                    self.stats["prior_" + why] += 1
                    continue
                cands.append(Candidate(mask=m, score=r.score, label=r.label, source=r.source,
                                       box=box, model_box=r.model_box, frame=frame_index))
        cands = mask_nms(cands, self.cfg.geometry.nms_iou)
        for c in cands:
            self._verify(image, c)                                          # 3 retrieve + 4 verify
            route(c, self.cfg)                                              # 6 route (5 in sequences)
            self._enforce_scope(c, self.scope)
        return cands

    @staticmethod
    def _enforce_scope(c: Candidate, scope) -> None:
        """The verified class, not the proposer's guess, decides whether a shape is in scope."""
        if scope and (c.final_class or c.label) not in scope and c.decision != "reject":
            c.decision = "reject"
            c.reasons.append("out_of_scope_after_verify")

    def _verify(self, image: np.ndarray, c: Candidate) -> None:
        crop = crop_with_margin(image, c.box, self.cfg.geometry.context_margin)
        req = VerifyRequest(
            crop=crop, context=image, mask_outline_context=outline_mask(image, c.mask),
            candidate_class=c.label, allowed_classes=self.cfg.class_names(),
            guidelines=self.retriever.guidelines(c.label),
            exemplars=self.retriever.exemplars(crop, c.label))
        for attempt in (1, 2):                                              # schema-validated, one retry
            self.stats["verifier_calls"] += 1
            try:
                c.verdict = Verdict.from_dict(self.verifier.verify(req), self.cfg.class_names())
                return
            except Exception as e:                                          # malformed or unreachable
                self.stats["verifier_errors"] += 1
                c.reasons.append(f"verifier_error_attempt{attempt}:{type(e).__name__}")
        c.verdict = None

    # ---- stage 5 for sequences: track linking and class voting
    def process_sequence(self, images: list[np.ndarray], task_id: int = 0, start: int = 0,
                         on_frame=None, should_stop=None,
                         seed_tracks: list[Candidate] | None = None) -> list[list[Candidate]]:
        frames = []
        for i, im in enumerate(images):
            if should_stop and should_stop():
                break
            cands = self.process_frame(im, start + i)
            frames.append(cands)
            if on_frame:
                on_frame(start + i, cands)
        self._link_and_vote(frames, task_id, seed_tracks)
        return frames

    def _link_and_vote(self, frames: list[list[Candidate]], task_id: int,
                       seed_tracks: list[Candidate] | None = None) -> None:
        live = [[c for c in f if c.decision != "reject"] for f in frames]
        # seed_tracks: last live frame of the previous chunk, so track IDs survive chunk boundaries
        prev: list[Candidate] = list(seed_tracks) if seed_tracks else []
        for cur in live:
            pairs = sorted(((mask_iou(p.mask, c.mask), p, c) for p in prev for c in cur), key=lambda t: -t[0])
            taken_p, taken_c = set(), set()
            for iou, p, c in pairs:
                if iou < self.cfg.geometry.link_iou:
                    break
                if id(p) in taken_p or id(c) in taken_c:
                    continue
                c.track_id = p.track_id
                taken_p.add(id(p)); taken_c.add(id(c))
            for c in cur:
                if c.track_id is None:
                    c.track_id = uuid.uuid4().hex[:10]
            prev = cur
        tracks: dict[str, list[Candidate]] = defaultdict(list)
        for cur in live:
            for c in cur:
                tracks[c.track_id].append(c)
        for tid, members in tracks.items():
            votes: dict[str, float] = defaultdict(float)
            for c in members:
                votes[c.final_class or c.label] += c.verdict.confidence if c.verdict else 0.3 * c.score
            total = sum(votes.values())
            winner = max(votes, key=votes.get)
            share = votes[winner] / total if total else 0.0
            if len(members) >= 3 and share >= self.cfg.routing.track_vote_margin:
                for c in members:
                    self._apply_vote(c, winner)
            self.store.save_track(id=tid, task_id=task_id, class_votes=dict(votes), final_class=winner,
                                  confidence=share, n_frames=len(members))

    def _apply_vote(self, c: Candidate, winner: str) -> None:
        spec = self.cfg.spec(c.label)
        thr = spec.accept_conf if spec.accept_conf is not None else self.cfg.routing.accept_conf
        v = c.verdict
        if (c.final_class or c.label) != winner:
            c.final_class = winner
            c.decision = "review"
            c.reasons.append("track_vote_override")
        elif (c.decision == "review" and v and v.cls == winner and v.is_whole_object and v.confidence >= thr
              and all(r.startswith("proposer_verifier_disagree") for r in c.reasons)):
            c.decision = "accept"                      # verifier and track consensus agree
            c.reasons.append("track_confirmed")

    # ---- full task run with write-back
    def run_task(self, adapter: AnnotationAdapter, task_id: int, sequence: bool = True,
                 frame_range: tuple[int, int] | None = None, classes: list[str] | None = None,
                 on_frame=None, should_stop=None) -> dict:
        run = self.store.new_run(task_id, {"org": self.cfg.org, "sequence": sequence,
                                           "frame_range": frame_range, "classes": classes,
                                           "routing": vars(self.cfg.routing)})
        all_frames = adapter.get_frames(task_id)
        a, b = frame_range or (0, len(all_frames) - 1)
        a, b = max(0, a), min(len(all_frames) - 1, b)
        images = all_frames[a:b + 1]
        self.stats.clear()
        self.scope = set(classes) if classes else None
        try:
            if sequence:
                results = self.process_sequence(images, task_id, a, on_frame, should_stop)
            else:
                results = []
                for i, im in enumerate(images):
                    if should_stop and should_stop():
                        break
                    cands = self.process_frame(im, a + i)
                    results.append(cands)
                    if on_frame:
                        on_frame(a + i, cands)
        finally:
            self.scope = None
        counts = self._write_results(adapter, task_id, results, a, run.id, classes)
        n = sum(counts.values()) or 1
        metrics = {"frames": len(results), "range": [a, a + len(results) - 1],
                   "stopped_early": len(results) < len(images), "decisions": dict(counts),
                   "review_rate": counts["review"] / n, "auto_accept_rate": counts["accept"] / n,
                   "stats": dict(self.stats)}
        self.store.finish_run(run.id, metrics, status="stopped" if metrics["stopped_early"] else "done")
        return {"run_id": run.id, "metrics": metrics, "results": results, "start": a}

    # ---- shared write-back: drafts only, never over human shapes
    def _write_results(self, adapter: AnnotationAdapter, task_id: int, results: list[list[Candidate]],
                       start: int, run_id: str, classes: list[str] | None) -> Counter:
        counts: Counter = Counter()
        scope_set = set(classes) if classes else None
        for k, cands in enumerate(results):
            fi = start + k
            human = adapter.existing_shapes(task_id, fi)
            out = []
            for c in cands:
                self._enforce_scope(c, scope_set)                           # track voting may have changed the class
                if any(mask_iou(c.mask, h["mask"]) > 0.5 for h in human):
                    c.decision = "reject"; c.reasons.append("overlaps_human_shape")
                counts[c.decision] += 1
                if c.decision == "reject":
                    continue
                out.append({"label": c.final_class or c.label, "mask": c.mask, "box": c.box,
                            "verdict": c.verdict.to_dict() if c.verdict else None,
                            "attributes": {"needs_review": c.decision == "review", "confidence": round(
                                c.verdict.confidence if c.verdict else 0.0, 3),
                                "source": ",".join(sorted(c.sources)), "run_id": run_id,
                                "track_id": c.track_id}})
            adapter.write_shapes(task_id, fi, out)
        return counts

    # ---- long videos: process and write in approve-able chunks, resumable via `state`
    @staticmethod
    def _chunk_summary(start: int, end: int, results: list[list[Candidate]]) -> dict:
        counts: Counter = Counter()
        tracks: dict[str, dict] = {}
        for cands in results:
            for c in cands:
                counts[c.decision] += 1
                if c.decision == "reject" or c.track_id is None:
                    continue
                t = tracks.setdefault(c.track_id, {"track_id": c.track_id, "label": c.final_class or c.label,
                                                   "frames": 0, "review": 0, "confidence": []})
                t["frames"] += 1
                t["review"] += int(c.decision == "review")
                if c.verdict:
                    t["confidence"].append(round(c.verdict.confidence, 3))
        for t in tracks.values():
            conf = t.pop("confidence")
            t["mean_confidence"] = round(sum(conf) / len(conf), 3) if conf else 0.0
        return {"range": [start, end], "frames": len(results), "decisions": dict(counts),
                "tracks": sorted(tracks.values(), key=lambda t: t["track_id"]),
                "partial": len(results) < end - start + 1}

    def run_task_chunked(self, adapter: AnnotationAdapter, task_id: int,
                         frame_range: tuple[int, int] | None = None, classes: list[str] | None = None,
                         chunk_frames: int | None = None, on_chunk=None, on_frame=None,
                         should_stop=None, state: dict | None = None) -> dict:
        """Chunked variant of run_task for 1000s-frame videos.

        - Only one chunk of candidates is held at a time; each approved chunk is written before
          the next is processed (the mock adapter still holds all images in memory).
        - on_chunk(info) -> "approve" | "reject" | "stop" (True/False also accepted). None approves.
          Rejected chunks write nothing. Approved uncertain shapes keep needs_review.
        - state={"done": [[a,b],...], "seed": [...]} is mutated in place; pass the same dict to
          resume. Only fully processed, approved chunks are marked done, so a stopped partial
          chunk is reprocessed on resume (mock writes are per-frame idempotent).
        - Track IDs are stitched across chunks by seeding the linker with the last live frame.
        """
        chunk_frames = int(getattr(self.cfg, "chunk_frames", 300) if chunk_frames is None else chunk_frames)
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1")
        all_frames = adapter.get_frames(task_id)
        a, b = frame_range or (0, len(all_frames) - 1)
        a, b = max(0, a), min(len(all_frames) - 1, b)
        state = state if state is not None else {}
        done: list = state.setdefault("done", [])
        seed = state.get("seed")
        run = self.store.new_run(task_id, {"org": self.cfg.org, "sequence": True, "chunked": True,
                                           "chunk_frames": chunk_frames, "frame_range": frame_range,
                                           "classes": classes, "routing": vars(self.cfg.routing)})
        self.stats.clear()
        self.scope = set(classes) if classes else None
        counts: Counter = Counter()
        chunks: list[dict] = []
        stopped = False
        n_processed = 0
        try:
            ca = a
            while ca <= b:
                if should_stop and should_stop():
                    stopped = True
                    break
                cb = min(ca + chunk_frames - 1, b)
                if [ca, cb] in done:                       # resume: skip an already approved chunk
                    ca = cb + 1
                    continue
                results = self.process_sequence(all_frames[ca:cb + 1], task_id, ca, on_frame,
                                                should_stop, seed_tracks=seed)
                partial = len(results) < cb - ca + 1
                seed = [c for c in results[-1] if c.decision != "reject"] if results else seed
                info = self._chunk_summary(ca, cb, results)
                decision = "approve"
                if on_chunk:
                    d = on_chunk(info)
                    decision = "approve" if d is True else "reject" if d is False else str(d)
                    if decision not in {"approve", "reject", "stop"}:
                        raise ValueError(f"on_chunk must return approve/reject/stop, got {decision!r}")
                info["decision"], info["written"] = decision, False
                if decision == "approve":
                    counts.update(self._write_results(adapter, task_id, results, ca, run.id, classes))
                    info["written"] = True
                    if not partial:
                        done.append([ca, cb])
                        # resume seed advances only past fully approved chunks, never stopped/rejected ones
                        state["seed"] = seed
                chunks.append(info)
                n_processed += len(results)
                if decision == "stop" or partial:
                    stopped = True
                    break
                ca = cb + 1
        finally:
            self.scope = None
        n = sum(counts.values()) or 1
        metrics = {"frames": n_processed, "range": [a, a + n_processed - 1] if n_processed else [a, a - 1],
                   "stopped_early": stopped, "decisions": dict(counts),
                   "review_rate": counts["review"] / n, "auto_accept_rate": counts["accept"] / n,
                   "stats": dict(self.stats), "chunked": True, "chunk_frames": chunk_frames,
                   "chunks": chunks, "completed_chunks": done}
        self.store.finish_run(run.id, metrics, status="stopped" if stopped else "done")
        return {"run_id": run.id, "metrics": metrics, "chunks": chunks, "state": state, "start": a}

    # ---- stage 8: learn from what humans changed
    def ingest_corrections(self, adapter: AnnotationAdapter, task_id: int, annotator: str | None = None) -> dict:
        """Log corrections, bank exemplars (human-final shapes as positives, deleted detections as
        hard negatives), and mine DRAFT guideline rules. Drafts need human approval to take effect."""
        frames = adapter.get_frames(task_id)
        n_corr = n_ex = 0
        for fi, (pred, final) in adapter.snapshot(task_id).items():
            db_rows = []
            for r in categorize_corrections(pred, final):
                mask = r.pop("_mask", None)
                if mask is not None and r["category"] == "extra":
                    add_exemplar_from_shape(self.store, self.embedder, frames[fi], mask, r["class_name"],
                                            self.cfg.geometry.context_margin, is_negative=True,
                                            task=task_id, frame=fi)
                    n_ex += 1
                db_rows.append({**r, "task_id": task_id, "frame": fi, "annotator": annotator})
            n_corr += self.store.add_corrections(db_rows)
            for f in final:
                add_exemplar_from_shape(self.store, self.embedder, frames[fi], f["mask"], f["label"],
                                        self.cfg.geometry.context_margin, task=task_id, frame=fi)
                n_ex += 1
        drafts = mine_draft_rules(self.store, self.cfg.mine_min_count)
        return {"corrections": n_corr, "exemplars": n_ex, "draft_rules": [d.text for d in drafts]}
