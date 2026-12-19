# Agent Demo Plan — 3 Days

Status: implementation and synthetic verification complete; live CVAT/Windows acceptance remains pending.
Date basis: decisions collected 2026-12-18. Deadline: demo in 3 days.

## 1. Locked decisions

| Decision | Value |
|---|---|
| Primary goal | Auto-annotate accurately |
| Scope | Both integrated: Windows overlay agent (`agent/`) + core pipeline (`pipeline.py`) |
| Sequence | Mock/synthetic demo first, real CVAT adapter after the demo |
| Domain | Video tracking, long videos (1000s of frames) |
| Classes (v1 demo) | Keep demo classes from `configs/example_org.yaml`: `crate`, `ball`, `cone`, with existing prompts/confusables/min_area |
| Output | Box tracks with persistent track IDs (no masks in v1) |
| Proposer | Local VLM returns boxes per frame (new backend, see §3) |
| Verifier | Existing VLM verifier (`openai_compat`); llama.cpp / LM Studio, OpenAI-compatible, offline |
| Embedder | Existing practice for v1 (config `color_hist` / callable); not a demo blocker |
| Autonomy | Supervised only for the demo: human approves every write batch before it is written |
| Interaction | Windows overlay HUD (`Ctrl+Alt+J`, double right-click); voice stays optional/off |
| Platform constraints | Windows only, local GPU available, offline / air-gapped (no cloud APIs) |
| Success gate (demo) | Human spot-check: approve/reject per chunk preview; rejected chunks are never written; accepted uncertain shapes carry `needs_review` |

### Explicit non-goals for the 3-day demo

- Real CVAT Enterprise/Community read/write (`CvatSdkAdapter` stays skeleton until after the demo).
- Mask/segmentation output; SAM2/SAM3 proposer.
- Fully autonomous writes; gold-set evaluation gate as a hard blocker.
- Training/fine-tuning any model.
- Voice quality work (`faster-whisper` stays as-is, disabled by default).

## 2. What already exists (verified in this repo)

- Pipeline state machine: propose → clean/box-from-mask → retrieve →
  verify → route → (`process_sequence` also links/votes tracks) → write-back → learn
  (`src/cvat_harness/pipeline.py:34`, `:88`, `:149`).
- Track linking by mask IoU (`geometry.link_iou`, default `0.3`) and class
  voting with `track_vote_margin` (`0.6`) for tracks of ≥3 frames
  (`pipeline.py:101`, `config.py:27`, `config.py:34`).
- Human-shape protection: a candidate overlapping an existing human shape
  (mask IoU > 0.5) is rejected, never overwritten (`pipeline.py:183`).
- Existing draft write attributes: `needs_review`, `confidence`, `source`,
  `run_id` (`pipeline.py:188`).
- Supervised/autonomous permission gate: supervised asks before writes,
  autonomous checks `max_frames_per_run` (default 300) (`agent/permissions.py:22`, `agent/session.py:73`).
- Agent annotate tool calls `harness.run_task(...)` over a frame range
  (`agent/tools.py:84`).
- OpenAI-compatible verifier for llama.cpp/LM Studio/vLLM/Ollama, with strict
  JSON/verdict parsing helpers (`backends/openai_compat.py:18`, `:46`).
  Note: the verifier prompt says it *"never draw[s] geometry"* (`openai_compat.py:31`) — detection is the new proposer's job.
- Mock CVAT adapter + synthetic demo path (`harness demo`, `harness-agent --demo` from `README.md`).

### Known demo-relevant gaps (the work)

1. **No box proposer.** The only proposers are `stub_color`, `sam3`,
   `callable` (`backends/base.py:36`). A VLM-based box proposer must be added
   and registered as `proposer` backend.
2. **Pipeline is mask-centric internally.** `RawCandidate` requires a mask
   (`types.py:13`); `run_task` writes `mask` + derived `box` (`pipeline.py:188`).
   For box tracks, the VLM proposer converts each returned box into a
   rectangular mask; downstream cleaning/NMS/linking then work unchanged,
   and the mock adapter writes box shapes for the demo.
3. **Long videos don't fit current run shape.** `run_task` loads the whole
   selected range into memory (`pipeline.py:155`) and the agent caps
   autonomous runs at 300 frames (`permissions.py:22`). The demo needs
   chunked, resumable execution with track stitching across chunk boundaries.
4. **Approval is per-plan/per-write in the agent layer, not per-chunk.**
   Supervised mode must preview each chunk's box tracks and wait for
   approve/reject before that chunk is written (see §4).
5. **Local VLM is not configured.** `configs/agent.yaml` planner/VLM model
   names are placeholders (`your-local-instruct-model` / `your-local-vision-model`);
   `configs/example_org.yaml` verifier is still `stub_color`.

## 3. Design for the demo

### 3.1 New proposer: `vlm_boxes`

- New backend `backends/vlm_boxes.py`, registered via `@register("proposer", "vlm_boxes")`
  (registry pattern in `backends/base.py:29`).
- Input: one frame (`image`, `frame_index`) — same `Proposer` protocol
  (`backends/base.py:13`); class list + prompts come from org config classes
  (demo: `crate`/`ball`/`cone`), exactly like the `callable` proposer receives
  `cfg.classes` (`backends/base.py:71`).
- Prompt: ask the VLM for one JSON object only:
  `{"boxes": [{"x_min":0.0,"y_min":0.0,"x_max":1.0,"y_max":1.0,"label":"<allowed class>","score":0.0-1.0}]}`
  with normalized coordinates (robust to frame size), all allowed classes,
  and the class prompts from config. Reuse the tolerant JSON extraction
  approach in `backends/openai_compat.py:18` (code fences/chatter tolerated),
  then strict-validate: label ∈ allowed classes, score ∈ [0,1],
  `0 ≤ x_min < x_max ≤ 1` (same y rule), drop/clamp invalid entries, count drops in stats.
- Convert each valid box to a rectangular boolean mask at frame resolution
  and return `RawCandidate(mask=rect, score=score, label=label, source="vlm_boxes", model_box=(x_min,y_min,x_max,y_max))`
  (`types.py:13`). Everything downstream (clean, priors, NMS, verify, route,
  track linking/voting) is reused unchanged.
- Transport: same OpenAI-compatible `/chat/completions` shape as the verifier
  (`openai_compat.py:56`): `base_url`, `model`, optional `api_key_env`,
  `timeout`, `temperature=0`. One image per request (the full frame, PNG base64).
- **Offline/stub fallback (demo safety):** if the endpoint is unreachable or
  returns unparseable output, the proposer config can fall back to the
  existing `stub_color` proposer so the demo still runs end-to-end on the
  synthetic video. Fallback is a config choice (`proposers:` list can hold
  both backends), not silent behaviour inside the VLM proposer: with only
  `vlm_boxes` configured, failures return zero candidates for that frame and
  are counted, never fabricate detections.

### 3.2 Config (demo defaults, all editable)

In `configs/example_org.yaml` (or a copy `configs/demo_org.yaml` — decide Day 1,
prefer a separate demo file so the example stays pristine):

```yaml
proposers:
  - backend: vlm_boxes
    params: {name: vlm_boxes, base_url: "http://localhost:1234/v1", model: "<LM Studio model id>", timeout: 60}
  - backend: stub_color        # synthetic-video fallback / side-by-side NMS source
    params: {name: stub_color, seed: 1}
verifier:
  backend: openai_compat
  params: {base_url: "http://localhost:1234/v1", model: "<same LM Studio model id>"}
```

`http://localhost:1234/v1` is the LM Studio default; llama.cpp server users
substitute their `base_url`/model. Model name remains a config value — the
demo must not hardcode a model id in code. If no VLM is running, demo config
uses `stub_color` proposer + existing stub verifier and says so in the run log.

Geometry/routing thresholds stay as-is for the demo (`link_iou: 0.3`,
`track_vote_margin: 0.6`, `accept_conf: 0.75`, `reject_conf: 0.85`); tuning is post-demo.

### 3.3 Chunked long-video execution

- Chunk size: `chunk_frames` (default 300, aligning with the existing
  `max_frames_per_run` cap in `permissions.py:22`); a 1000s-frame video runs
  as sequential chunks, each independently previewed/approved/written.
- Resumability: run state already persisted per run/track in `Store`
  (`storage.py:164`); demo adds: completed chunk ranges recorded on the run,
  so a stopped/crashed demo resumes from the next unapproved chunk instead of
  restarting. Stop button halts between frames (existing `should_stop` in
  `pipeline.py:92`), and therefore between chunks.
- Track stitching: linking already propagates `track_id` across consecutive
  frames by IoU (`pipeline.py:105`). Across chunk boundaries, seed each new
  chunk's linker with the last frame's live tracks (id + mask/box) from the
  previous approved chunk, so IDs persist; a track not seen within the chunk
  boundary window simply ends (no resurrection logic in v1 beyond the seed frame);
  class voting runs per chunk over that chunk's members, with the track
  record updated in `Store.save_track`.
- Memory: process/stream chunk-by-chunk (do not materialise a whole
  1000s-frame video); the demo change is scoped to the agent tool/run path
  over the mock adapter, not a rewrite of `run_task` internals. If touching
  `run_task`, keep its signature/results shape compatible with `agent/tools.py:84`.

### 3.4 Supervised approval per chunk (human spot-check)

- Reuse supervised mode (`permissions.py:16`): every write is gated by an
  explicit human decision. The gate moves from "approve the plan" to
  "approve this chunk" for long runs:
  1. Agent processes chunk → box tracks + per-track summary (class, frames,
     vote share, mean confidence, review count).
  2. Overlay shows the summary/preview (existing HUD/track labels in `agent/ui.py:83`).
  3. Human chooses: **Approve chunk** (write drafts), **Reject chunk**
     (write nothing, continue/stop), or **Stop** (halt run, keep previous chunks).
  4. Only approved chunks reach `adapter.write_shapes`; uncertain shapes are
     written with `needs_review: true` (existing attribute logic, `pipeline.py:190`),
     accepted shapes as drafts — never overwriting human shapes (`pipeline.py:183`).
  5. Every decision appended to `agent_audit.jsonl` (existing behaviour): chunk
     range, track counts, approve/reject, frame range, model/source.
- Snapshot/undo: keep existing pre-run snapshot semantics on the mock adapter
  for the demo; real CVAT snapshot/restore remains post-demo work.

### 3.5 Demo data

- Synthetic long video (mock adapter / existing demo-data path): `crate`/`ball`/`cone`
  moving across ≥1000 frames (or ≥4 chunks at 300), including at least one
  confusable crossing and one disappearance/reappearance to exercise linking,
  voting, and `needs_review` routing.
- Demo script (narrated, ≤10 min): summon overlay → type/choose
  "track crate, ball, cone in frames 0..end" → watch chunk 1 preview →
  approve → reject chunk 2 deliberately → approve chunk 3 → stop mid-run →
  resume → undo last run → show audit log + track list.

## 4. Day-by-day checklist

### Day 1 — Proposer + chunking core

- [x] Add `backends/vlm_boxes.py` (`vlm_boxes` proposer): prompt build, JSON
      parse/validate, box→rectangular-mask conversion, error counting.
- [x] Register in `backends/base.py` build path; unit tests with a fake
      transport (mock HTTP or injected callable) — no live VLM needed for CI:
      valid boxes, fences/chatter, invalid label/score/coords dropped,
      endpoint down → zero candidates + stat. (`tests/test_vlm_boxes.py`)
- [x] Demo config (`configs/demo_org.yaml`): `vlm_boxes` (+ optional
      `stub_color`), `openai_compat` verifier, LM Studio `base_url`/model placeholder documented.
- [x] Chunked execution in the agent run path: `chunk_frames`, per-chunk
      `process_sequence`, cross-chunk track seeding, resumable completed-range
      bookkeeping; tests: track ID survives a chunk boundary, resume skips done chunks.
      (`Harness.run_task_chunked`, `tests/test_chunked.py`; agent `annotate` now uses it.)
- [x] Manual check: `harness demo` still passes; `pytest` green.

Day 1 outcome: 44 passed, 1 skipped (pre-existing UI skip). Original demo gate PASS.
Additional 1000-frame smoke run: chunks [0,299], [300,599], [600,899], [900,999], all completed;
one crate track kept the same ID across every chunk boundary. Resume seed is persisted only for
fully approved chunks, so stopped/rejected chunks cannot corrupt a resumed run.

### Day 2 — Supervised overlay loop on mock

- [x] Per-chunk preview + approve/reject/stop in the overlay tool flow
      (`agent/tools.py`, `agent/session.py`, `agent/ui.py`); reject writes nothing.
- [x] Audit entries per chunk decision; `needs_review` on uncertain drafts visible in preview.
- [x] Synthetic long-video demo task (≥1000 frames, confusable crossing, exit/re-entry).
      (`make_tracking_scene`; `harness-agent --demo`, configurable with `--demo-frames`.)
- [x] Tests: supervised reject ⇒ zero `write_shapes` calls for that chunk;
      approve ⇒ drafts written with attributes; stop between chunks halts cleanly.
      Also: same-command resume, audit events, HUD buttons, and a real worker-thread →
      chunk-dialog → approval → write Controller round trip (offscreen Qt).
- [x] Windows/offscreen check: HUD approve/reject/stop, overlay drawing, Controller flow and stop wake-up.
      Physical global-hotkey/click-through interaction remains a Day 3 human rehearsal item;
      real pynput listeners were already known-untested.

Day 2 outcome: 54 passed, 0 skipped (PySide6 installed; offscreen Qt on Windows).
Safety behaviour: Stop before chunk approval writes no partial unapproved shapes; the same command
resumes that chunk later. Supervised 1000-frame smoke run completed four 300-frame chunk decisions
in 12.4s: chunks 0-299, 600-899 and 900-999 approved, chunk 300-599 rejected. Exactly 700 frames
were written, no frame in the rejected chunk was written, and all four chunk_gate records were audited.

### Day 3 — Demo hardening + handoff

- [ ] Full dress rehearsal with the exact demo script; fix only demo-blocking issues.
- [ ] If a local VLM is available, one live run (`vlm_boxes` + `openai_compat`
      verifier) on the synthetic video; record model id + `base_url` used in the demo notes.
      If not, rehearse the stub-fallback path and say so in the demo.
- [ ] `pytest` fully green; README demo section updated; this plan's checklist ticked with outcomes.
- [ ] Post-demo handoff list written (see §6) — no silent scope creep into real CVAT.

## 5. Acceptance criteria (demo day)

1. `pytest` passes (existing + new tests), no GPU/CVAT required.
2. Demo runs a ≥1000-frame synthetic video as multiple ≤300-frame chunks
   without loading the whole video at once; tracks keep IDs across chunks.
3. Nothing is written without explicit per-chunk human approval; a rejected
   chunk produces zero writes and an audit entry.
4. Approved chunks write box-track drafts; uncertain shapes have
   `needs_review`; human (pre-existing) shapes are never overwritten.
5. Stop halts between frames/chunks; resume continues from the next
   unapproved chunk; undo restores the pre-run snapshot (mock).
6. With a local LM Studio/llama.cpp VLM configured, proposals come from
   `vlm_boxes` and verification from `openai_compat`; with it off, the
   documented stub fallback runs the same demo.
7. Audit log shows every command, chunk decision, and write.

## 6. Remaining live acceptance work

1. Install the optional CVAT SDK, configure credentials through environment
   variables, and smoke-test the adapter against the target CVAT version. The
   adapter reads rectangle/polygon bounds, writes rectangle drafts, maps label
   attributes, snapshots harness-owned drafts, and restores those drafts without
   deleting human annotations. It does not write masks or restore arbitrary CVAT
   tags/tracks.
2. Build a Ground Truth task/job and record a real baseline (`POST /v1/eval`).
3. Tune per-class thresholds on the gold set; replace demo classes
   (`crate`/`ball`/`cone`) with production classes/prompts.
4. Decide on a stronger proposer for masks (SAM-class) behind the same
   proposer interface; introduce the evaluation gate as a write blocker.
5. Run the Windows workstation check for click-through, DPI, real hotkey and
   microphone behavior. The overlay now spans the virtual desktop and the HUD
   includes a drag-to-calibrate canvas picker; zoom/pan changes still require
   recalibration.

## 7. Risks & mitigations

| Risk | Mitigation in this plan |
|---|---|
| VLM boxes are poor / format-unstable | Strict validation + drop-invalid, stub fallback config, verifier + track vote already downstream; demo needs mechanics, not accuracy claims |
| LM Studio model id/port unknown | Config-driven `base_url`/`model` (LM Studio default `localhost:1234`); never hardcoded in code; demo rehearsed without it |
| 1000s of frames overwhelm a run | 300-frame chunks, streaming per chunk, resumable, supervised stop |
| Track ID breaks at chunk boundary | Seed linker with previous chunk's last live tracks; test asserts ID continuity |
| Accidental overwrite of human annotations | Existing overlap rejection (`pipeline.py:183`) + per-chunk approval + snapshot/undo + audit |
| 3-day scope creep into real CVAT | Real adapter is §6, after the demo; mock-first sequence is a locked decision |
| Windows overlay quirks untested | Day 2 manual Windows check; voice remains optional/off for the demo |

## 8. Open items (defaulted, changeable)

- LM Studio model id: **TBD by user** — config placeholder until provided; demo does not block on it.
- Chunk size: default `300` frames (matches existing limit); adjustable in config.
- Demo classes: `crate`/`ball`/`cone` kept as-is for the demo (locked decision).
- Approval granularity: per chunk (not per frame, not per run) — the only
  granularity that fits both "approve every write" and 1000s-frame videos.
