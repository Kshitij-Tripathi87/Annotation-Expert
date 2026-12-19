"""Gold-set scoring and the release gate."""
from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import box_from_mask, box_iou, mask_iou

HIGHER_IS_BETTER = ["precision", "recall", "mean_mask_iou", "class_accuracy", "box_tightness",
                    "auto_accept_precision"]


def _match(preds: list[dict], gts: list[dict], thr: float):
    pairs = sorted(((mask_iou(p["mask"], g["mask"]), i, j)
                    for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    mp, mg, out = set(), set(), []
    for iou, i, j in pairs:
        if iou < thr:
            break
        if i in mp or j in mg:
            continue
        mp.add(i); mg.add(j); out.append((i, j, iou))
    return out


def evaluate(preds_by_frame: dict[int, list[dict]], gold_by_frame: dict[int, list[dict]],
             iou_thr: float = 0.5) -> dict:
    """Shapes: {label, mask, box?, accepted?}. If 'accepted' is present it scores auto-accept precision."""
    tp = fp = fn = 0
    ious, cls_ok, cls_n, tight = [], 0, 0, []
    acc_tp = acc_n = 0
    per: dict[str, dict] = {}
    for f in set(preds_by_frame) | set(gold_by_frame):
        preds, gts = preds_by_frame.get(f, []), gold_by_frame.get(f, [])
        matches = _match(preds, gts, iou_thr)
        mp = {i: (j, iou) for i, j, iou in matches}
        for i, p in enumerate(preds):
            pc = per.setdefault(p["label"], {"tp": 0, "fp": 0, "fn": 0})
            if i in mp and gts[mp[i][0]]["label"] == p["label"]:
                tp += 1; pc["tp"] += 1; ok = True
            else:
                fp += 1; pc["fp"] += 1; ok = False
            if p.get("accepted"):
                acc_n += 1; acc_tp += int(ok)
            if i in mp:
                j, iou = mp[i]
                ious.append(iou); cls_n += 1; cls_ok += int(gts[j]["label"] == p["label"])
                box = p.get("box") or box_from_mask(p["mask"])
                tight.append(box_iou(box, box_from_mask(gts[j]["mask"])))
        matched_g_ok = {j for i, (j, _) in mp.items() if gts[j]["label"] == preds[i]["label"]}
        for j, g in enumerate(gts):
            if j not in matched_g_ok:
                fn += 1
                per.setdefault(g["label"], {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1
    div = lambda a, b: a / b if b else 0.0
    m = {"precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
         "mean_mask_iou": div(sum(ious), len(ious)), "class_accuracy": div(cls_ok, cls_n),
         "box_tightness": div(sum(tight), len(tight)), "tp": tp, "fp": fp, "fn": fn,
         "per_class": {k: {"precision": div(v["tp"], v["tp"] + v["fp"]),
                           "recall": div(v["tp"], v["tp"] + v["fn"])} for k, v in per.items()}}
    if acc_n:
        m["auto_accept_precision"] = acc_tp / acc_n
    return m


@dataclass
class GateResult:
    passed: bool
    regressions: list = field(default_factory=list)
    improvements: list = field(default_factory=list)


def gate(candidate: dict, baseline: dict, tolerance: float = 0.01) -> GateResult:
    """Promote only if no primary metric regresses beyond tolerance."""
    reg, imp = [], []
    for k in HIGHER_IS_BETTER:
        if k in candidate and k in baseline:
            d = candidate[k] - baseline[k]
            if d < -tolerance:
                reg.append((k, round(baseline[k], 3), round(candidate[k], 3)))
            elif d > tolerance:
                imp.append((k, round(baseline[k], 3), round(candidate[k], 3)))
    return GateResult(not reg, reg, imp)


def shapes_from_candidates(frames: list[list]) -> dict[int, list[dict]]:
    """Harness output (accepted + review shapes, rejects excluded) as eval shapes."""
    out: dict[int, list[dict]] = {}
    for fi, cands in enumerate(frames):
        out[fi] = [{"label": c.final_class or c.label, "mask": c.mask, "box": c.box,
                    "accepted": c.decision == "accept"} for c in cands if c.decision != "reject"]
    return out
