"""Zero-shot image-to-AudioSet-node baseline with a CLIP model.

An external baseline that uses neither the visual vocabulary nor the rule
table: each image is compared with the names of the 240 AudioSet nodes through
image-text similarity. Two steps, one subcommand each.

``score``  (GPU; torch and transformers)
    Cosine similarity between every image and every node. A node is encoded
    with a fixed set of text templates whose embeddings are averaged. Writes
    ``scores.npz`` (images x nodes) and ``score_meta.json``.

``predict``  (numpy only)
    Turns the similarities into a set of nodes per image and writes one
    prediction JSON per evaluation image, in the format the evaluation scripts
    read (``core.nodes``), plus ``calibration.json`` and ``ranking_metrics.json``.

From similarities to a node set
    The similarities of an image are turned into a distribution over the 240
    nodes with the model's own temperature (softmax of ``logit_scale * cos``).
    A node is predicted when its probability reaches a threshold, keeping at
    most ``k`` nodes; an image with no node above the threshold gets an empty
    prediction. The threshold and ``k`` are the only free choices. They are
    selected on images that are NOT in the evaluation set, against the
    pseudo-reference; nothing is tuned on the evaluation images. A threshold
    of 0 is plain top-``k``.

    ``--objective`` says what is maximised on those development images:

    ``nonempty``  mean exact-node F1 over the images whose pseudo-reference is
        not empty: agreement where there is something to find. It is the
        regime of the main comparison and the choice most favourable to the
        baseline there. It leads to a low threshold, so the baseline hardly
        ever abstains.
    ``all``  mean exact-node F1 over every image, with the convention of the
        automatic metric (both sets empty counts 1). An empty prediction is
        then rewarded wherever the reference is empty, so a weak ranker is
        pushed towards abstaining: predicting nothing at all already scores
        the share of empty references. It gives the conservative operating
        point and is kept to show the trade-off, not as a measure of agreement.

    ``calibration.json`` records the objective, the whole grid, the score of
    never predicting anything and whether the chosen threshold is the highest
    of the grid, in which case the grid and not the data set the limit.

    The pseudo-reference is built with the rule table, so either selection
    tunes the baseline to that annotation. It is a choice in favour of the
    baseline and has to be reported as such.

Ranking metrics
    A similarity model ranks all nodes, so ``predict`` also reports, on the
    evaluation images with a non-empty pseudo-reference and without any
    threshold: precision at 1, R-precision and mean average precision, with
    bootstrap intervals over images, next to the value expected from a random
    ranking.

Example::

    python -m scripts.run_clip_zeroshot score \\
      --image-dir ../data/subsets/vg_5000_images \\
      --output-dir outputs/clip_zeroshot_vith14

    python -m scripts.run_clip_zeroshot predict \\
      --scores outputs/clip_zeroshot_vith14/scores.npz \\
      --reference-per-image outputs/metrics_5000/audioset_summary_final_per_image.csv \\
      --eval-manifest outputs/manifests/3000/predictions_manifest_3000.csv \\
      --objective nonempty \\
      --output-dir outputs/clip_zeroshot_vith14_nonempty

``build_prediction_manifest.py`` reads ``<output-dir>/json`` like a Workflow A
run: the system is labelled ``unknown/<name of output-dir>``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from metrics.audioset_leaf_vocab import allowed_audioset_leaf_nodes


DEFAULT_MODEL_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
PROMPT_VERSION = "clip_zeroshot_v1"
# Fixed before any image was scored. The node name is used as AudioSet writes it.
TEMPLATES = (
    "{}",
    "a photo of {}",
    "a photo of a scene where you can hear {}",
)
# Grid of the operating point. Threshold 0 is plain top-k.
THRESHOLDS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
MAX_NODES = (1, 2, 3, 5, 8)
OBJECTIVES = {
    "all": ("mean_f1", "mean exact-node F1 over all development images (both sets empty = 1)"),
    "nonempty": ("mean_f1_nonempty_reference",
                 "mean exact-node F1 over the development images with a non-empty pseudo-reference"),
}


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def load_clip(model_id: str, revision: str | None, device: str):
    """(model, image_processor, tokenizer). Kept apart so tests can replace it."""
    from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

    model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
    image_processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return model, image_processor, tokenizer


def _features(output: Any):
    """Projected embedding of ``get_image_features`` / ``get_text_features``:
    a tensor in transformers 4, an output object with ``pooler_output`` in 5."""
    import torch

    return output if torch.is_tensor(output) else output.pooler_output


def _normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def encode_nodes(model, tokenizer, names: list[str], device: str):
    """One embedding per node: mean over the templates of the normalised text
    embeddings, normalised again."""
    import torch

    per_template = []
    with torch.no_grad():
        for template in TEMPLATES:
            tokens = tokenizer([template.format(name) for name in names], padding="max_length", max_length=77,
                               truncation=True, return_tensors="pt")
            tokens = {k: v.to(device) for k, v in tokens.items() if k in ("input_ids", "attention_mask")}
            per_template.append(_normalize(_features(model.get_text_features(**tokens)).float()))
    return _normalize(torch.stack(per_template).mean(dim=0))


def _load_image(path: Path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def run_score(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from concurrent.futures import ThreadPoolExecutor

    image_dir = Path(args.image_dir)
    if args.image_ids:
        ids = [line.strip() for line in Path(args.image_ids).read_text(encoding="utf-8").splitlines() if line.strip()]
        missing = [i for i in ids if not (image_dir / f"{i}.jpg").is_file()]
        if missing:
            raise SystemExit(f"STOP: {len(missing)} ids of --image-ids have no image in {image_dir}, e.g. {missing[:5]}")
    else:
        ids = sorted(p.stem for p in image_dir.glob("*.jpg"))
    if not ids:
        raise SystemExit(f"STOP: no .jpg images in {image_dir}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    nodes = list(allowed_audioset_leaf_nodes())
    print(f"{len(ids)} images, {len(nodes)} nodes, {len(TEMPLATES)} templates, model {args.model_id} on {device}")
    started = time.time()
    model, image_processor, tokenizer = load_clip(args.model_id, args.revision, device)
    text = encode_nodes(model, tokenizer, [n["name"] for n in nodes], device)

    rows, kept, failed = [], [], []
    checked = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool, torch.no_grad():
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]

            def safe_load(image_id: str):
                try:
                    return _load_image(image_dir / f"{image_id}.jpg")
                except Exception as exc:  # unreadable file: recorded, not fatal
                    return exc

            loaded = list(pool.map(safe_load, batch_ids))
            good = [(i, im) for i, im in zip(batch_ids, loaded) if not isinstance(im, Exception)]
            failed.extend(i for i, im in zip(batch_ids, loaded) if isinstance(im, Exception))
            if not good:
                continue
            pixels = image_processor(images=[im for _, im in good], return_tensors="pt")["pixel_values"].to(device)
            image = _normalize(_features(model.get_image_features(pixel_values=pixels)).float())
            if not checked:
                # The projected embedding must be the one the model itself uses for its logits.
                manual = _normalize(model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output).float())
                worst = float(torch.nn.functional.cosine_similarity(image, manual).min())
                if worst < 0.999:
                    raise SystemExit(f"STOP: get_image_features does not return the projected embedding (cosine {worst:.4f}).")
                checked = True
            rows.append((image @ text.T).cpu().numpy().astype(np.float32))
            kept.extend(i for i, _ in good)
            if (start // args.batch_size) % 20 == 0:
                print(f"  {len(kept)}/{len(ids)} images", flush=True)

    cosine = np.concatenate(rows, axis=0)
    logit_scale = float(model.logit_scale.detach().exp())
    np.savez_compressed(out / "scores.npz", image_ids=np.array(kept), node_ids=np.array([n["id"] for n in nodes]),
                        node_names=np.array([n["name"] for n in nodes]), cosine=cosine,
                        logit_scale=np.float32(logit_scale))
    meta = {
        "prompt_version": PROMPT_VERSION, "model_id": args.model_id,
        "model_commit": getattr(model.config, "_commit_hash", None), "requested_revision": args.revision,
        "templates": list(TEMPLATES), "n_nodes": len(nodes), "n_images": len(kept), "failed_images": failed,
        "logit_scale": logit_scale, "embedding_dim": int(text.shape[1]), "device": device,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "image_processor": type(image_processor).__name__, "seconds": round(time.time() - started, 1),
    }
    (out / "score_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    probabilities = softmax(logit_scale * cosine[:3].astype(np.float64))
    for image_id, p in zip(kept[:3], probabilities):
        top = np.argsort(-p)[:5]
        print(f"  image {image_id}: " + "; ".join(f"{nodes[j]['name']} {p[j]:.2f}" for j in top))
    print(f"logit scale {logit_scale:.2f}; cosine range [{cosine.min():.3f}, {cosine.max():.3f}]; "
          f"{len(failed)} unreadable images; {meta['seconds']} s")
    print(f"[OK] {out / 'scores.npz'}")


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def read_references(path: Path) -> dict[str, frozenset[str]]:
    """image_id -> nodes of the pseudo-reference (the same on every row of an image)."""
    references: dict[str, frozenset[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if "gt_audioset_tags" not in row:
                raise SystemExit(f"STOP: {path} has no gt_audioset_tags column; it is not an AudioSet per-image CSV.")
            tags = frozenset(t for t in (row["gt_audioset_tags"] or "").split("|") if t)
            previous = references.setdefault(row["image_id"], tags)
            if previous != tags:
                raise SystemExit(f"STOP: image {row['image_id']} has two different pseudo-references in {path}.")
    return references


def read_eval_ids(args: argparse.Namespace) -> list[str]:
    if bool(args.eval_manifest) == bool(args.eval_ids):
        raise SystemExit("STOP: give exactly one of --eval-manifest and --eval-ids.")
    if args.eval_ids:
        ids = [line.strip() for line in Path(args.eval_ids).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        with open(args.eval_manifest, encoding="utf-8", newline="") as f:
            ids = [row["image_id"] for row in csv.DictReader(f)]
    return sorted(set(ids))


def f1_table(order_hits: np.ndarray, top_probs: np.ndarray, n_ref: np.ndarray, threshold: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-image exact-node F1 and number of predicted nodes for one operating
    point. ``order_hits[i, j]`` says whether the j-th most probable node of
    image i is in its reference."""
    n_pred = np.minimum((top_probs >= threshold).sum(axis=1), k)
    cumulative = np.concatenate([np.zeros((len(order_hits), 1)), np.cumsum(order_hits, axis=1)], axis=1)
    tp = cumulative[np.arange(len(order_hits)), n_pred]
    f1 = np.where(n_pred + n_ref > 0, 2 * tp / np.maximum(n_pred + n_ref, 1), 1.0)
    return f1, n_pred


def ranking_metrics(probabilities: np.ndarray, reference_mask: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Threshold-free quality of the ranking on images with a non-empty reference."""
    keep = reference_mask.sum(axis=1) > 0
    p, ref = probabilities[keep], reference_mask[keep]
    n_ref = ref.sum(axis=1)
    order = np.argsort(-p, axis=1, kind="stable")
    hits = np.take_along_axis(ref, order, axis=1).astype(np.float64)
    precision_at_1 = hits[:, 0]
    ranks = np.arange(1, hits.shape[1] + 1)
    r_precision = np.array([hits[i, : int(n_ref[i])].mean() for i in range(len(hits))])
    average_precision = (np.cumsum(hits, axis=1) / ranks * hits).sum(axis=1) / n_ref
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hits), size=(n_boot, len(hits)))

    def with_ci(values: np.ndarray) -> dict[str, float]:
        boots = values[idx].mean(axis=1)
        low, high = np.percentile(boots, [2.5, 97.5])
        return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}

    # A random ranking puts a reference node first with probability |ref| / nodes;
    # the same value is the expected R-precision and, to a close approximation, the expected AP.
    chance = float((n_ref / ref.shape[1]).mean())
    return {"n_images": int(keep.sum()), "n_nodes": int(ref.shape[1]), "precision_at_1": with_ci(precision_at_1),
            "r_precision": with_ci(r_precision), "mean_average_precision": with_ci(average_precision),
            "expected_from_random_ranking": chance, "n_boot": n_boot, "seed": seed}


def run_predict(args: argparse.Namespace) -> None:
    data = np.load(args.scores, allow_pickle=False)
    image_ids = [str(i) for i in data["image_ids"]]
    node_ids = [str(i) for i in data["node_ids"]]
    node_names = [str(i) for i in data["node_names"]]
    logit_scale = float(data["logit_scale"])
    probabilities = softmax(logit_scale * data["cosine"].astype(np.float64))
    meta_path = Path(args.scores).with_name("score_meta.json")
    score_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    references = read_references(Path(args.reference_per_image))
    eval_set = set(read_eval_ids(args))
    position = {image_id: i for i, image_id in enumerate(image_ids)}
    node_index = {node_id: j for j, node_id in enumerate(node_ids)}
    unknown = sorted({t for tags in references.values() for t in tags} - set(node_ids))
    if unknown:
        raise SystemExit(f"STOP: the pseudo-reference has nodes that are not among the scored nodes, e.g. {unknown[:5]}")

    eval_ids = [i for i in image_ids if i in eval_set]
    dev_ids = [i for i in image_ids if i not in eval_set and i in references]
    not_scored = sorted(eval_set - set(image_ids))
    no_reference = [i for i in eval_ids if i not in references]
    if len(dev_ids) < args.min_dev_images:
        raise SystemExit(f"STOP: only {len(dev_ids)} scored images outside the evaluation set have a pseudo-reference; "
                         f"at least {args.min_dev_images} are needed to choose the operating point.")
    if no_reference:
        raise SystemExit(f"STOP: {len(no_reference)} evaluation images have no pseudo-reference in "
                         f"{args.reference_per_image}, e.g. {no_reference[:5]}")

    def reference_mask(ids: list[str]) -> np.ndarray:
        mask = np.zeros((len(ids), len(node_ids)), dtype=bool)
        for row, image_id in enumerate(ids):
            for tag in references[image_id]:
                mask[row, node_index[tag]] = True
        return mask

    # ---- operating point, on the development images only ---------------------
    k_max = max(args.max_nodes)
    dev_p = probabilities[[position[i] for i in dev_ids]]
    dev_ref = reference_mask(dev_ids)
    order = np.argsort(-dev_p, axis=1, kind="stable")[:, :k_max]
    top_probs = np.take_along_axis(dev_p, order, axis=1)
    order_hits = np.take_along_axis(dev_ref, order, axis=1).astype(np.float64)
    n_ref = dev_ref.sum(axis=1)
    empty = n_ref == 0
    grid = []
    for threshold in args.thresholds:
        for k in args.max_nodes:
            f1, n_pred = f1_table(order_hits, top_probs, n_ref, threshold, k)
            grid.append({"threshold": threshold, "max_nodes": k, "mean_f1": float(f1.mean()),
                         "mean_f1_nonempty_reference": float(f1[~empty].mean()) if (~empty).any() else None,
                         "abstention_empty_reference": float((n_pred[empty] == 0).mean()) if empty.any() else None,
                         "nodes_per_image": float(n_pred.mean())})
    objective_key, objective_text = OBJECTIVES[args.objective]
    if args.objective == "nonempty" and not (~empty).any():
        raise SystemExit("STOP: no development image has a non-empty pseudo-reference.")
    # Highest value of the objective; ties go to the higher threshold, then to fewer nodes.
    best = max(grid, key=lambda g: (round(g[objective_key], 12), g["threshold"], -g["max_nodes"]))
    threshold, k = best["threshold"], best["max_nodes"]
    at_top_of_grid = threshold == max(args.thresholds) and len(args.thresholds) > 1
    never_predicting = float(empty.mean())                     # mean F1 over all images of an always-empty prediction

    out = Path(args.output_dir)
    json_dir = out / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    stale = sorted(p.name for p in json_dir.glob("*.json") if p.stem not in set(eval_ids))
    if stale:
        raise SystemExit(f"STOP: {json_dir} holds {len(stale)} predictions of images outside this evaluation set, "
                         f"e.g. {stale[:5]}. Use an empty --output-dir.")

    # ---- predictions for the evaluation images -------------------------------
    n_nodes_written = 0
    n_empty = 0
    for image_id in eval_ids:
        p = probabilities[position[image_id]]
        chosen = [j for j in np.argsort(-p, kind="stable")[:k] if p[j] >= threshold]
        n_nodes_written += len(chosen)
        n_empty += not chosen
        prediction = {
            "core": {
                "image_id": image_id,
                "scene": {"label": "unknown", "indoor_outdoor": "unknown"},
                "nodes": [{"node_id": f"n{rank + 1}", "audioset_id": node_ids[j], "audioset_name": node_names[j],
                           "node_type": "zero_shot", "evidence": "image-text similarity",
                           "probability": round(float(p[j]), 6), "visual_evidence_terms": []}
                          for rank, j in enumerate(chosen)],
                "caption": "",
            },
            "metadata": {
                "workflow": "clip_zeroshot", "model_id": score_meta.get("model_id", ""), "call_mode": "zero_shot",
                "prompt_version": score_meta.get("prompt_version", PROMPT_VERSION),
                "probability_threshold": threshold, "max_nodes": k, "objective": args.objective,
            },
        }
        (json_dir / f"{image_id}.json").write_text(json.dumps(prediction, ensure_ascii=False), encoding="utf-8")

    calibration = {
        "objective": args.objective, "objective_description": objective_text,
        "tie_break": "higher threshold, then fewer nodes",
        "chosen_threshold_is_highest_of_grid": bool(at_top_of_grid),
        "mean_f1_of_never_predicting": never_predicting,
        "n_development_images": len(dev_ids), "n_development_empty_reference": int(empty.sum()),
        "n_evaluation_images": len(eval_ids), "evaluation_images_not_scored": not_scored,
        "chosen": best, "grid": grid, "reference_per_image": str(args.reference_per_image),
        "evaluation_ids_from": str(args.eval_manifest or args.eval_ids), "scores": str(args.scores),
        "score_meta": score_meta,
    }
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    eval_p = probabilities[[position[i] for i in eval_ids]]
    ranking = ranking_metrics(eval_p, reference_mask(eval_ids), args.n_boot, args.seed)
    (out / "ranking_metrics.json").write_text(json.dumps(ranking, indent=2), encoding="utf-8")

    print(f"Development images (outside the evaluation set): {len(dev_ids)}, {int(empty.sum())} with an empty pseudo-reference.")
    print(f"{'threshold':>10}{'max nodes':>10}{'mean F1':>9}{'F1 non-empty':>14}{'abstains, empty':>17}{'nodes/img':>11}")
    for g in sorted(grid, key=lambda g: -g[objective_key])[:8]:
        print(f"{g['threshold']:>10}{g['max_nodes']:>10}{g['mean_f1']:>9.3f}{g['mean_f1_nonempty_reference']:>14.3f}"
              f"{g['abstention_empty_reference']:>17.1%}{g['nodes_per_image']:>11.2f}")
    print(f"\nObjective ({args.objective}): {objective_text}.")
    print(f"Chosen on the development images: probability >= {threshold}, at most {k} nodes.")
    if at_top_of_grid:
        print(f"NOTE: the chosen threshold is the highest of the grid, so the grid sets the limit, not the data. "
              f"Never predicting anything scores a mean F1 of {never_predicting:.3f} over all development images.")
    print(f"Evaluation images written: {len(eval_ids)} ({len(not_scored)} of the evaluation set were not scored); "
          f"{n_nodes_written / max(1, len(eval_ids)):.2f} nodes per image; {n_empty / max(1, len(eval_ids)):.1%} with no node.")
    print(f"Ranking on the {ranking['n_images']} evaluation images with a non-empty pseudo-reference "
          f"(random ranking: {ranking['expected_from_random_ranking']:.3f}):")
    for name in ("precision_at_1", "r_precision", "mean_average_precision"):
        r = ranking[name]
        print(f"  {name:24s}{r['mean']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")
    print(f"[OK] {json_dir}, {out / 'calibration.json'}, {out / 'ranking_metrics.json'}")


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="Image-text similarity of every image with every node (GPU).")
    score.add_argument("--image-dir", required=True, help="Directory holding <image_id>.jpg.")
    score.add_argument("--image-ids", default=None, help="Text file with image ids, one per line. Default: every .jpg.")
    score.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    score.add_argument("--revision", default=None, help="Commit of the model repository. Default: the current one.")
    score.add_argument("--batch-size", type=int, default=32)
    score.add_argument("--workers", type=int, default=8, help="Threads that decode images.")
    score.add_argument("--device", default=None, help="Default: cuda when available.")
    score.add_argument("--output-dir", required=True)
    score.set_defaults(run=run_score)

    predict = sub.add_parser("predict", help="Node set per image and prediction JSONs (no GPU).")
    predict.add_argument("--scores", required=True, help="scores.npz written by the score step.")
    predict.add_argument("--reference-per-image", required=True,
                         help="AudioSet per-image CSV that covers the development and the evaluation images "
                              "(gt_audioset_tags column).")
    predict.add_argument("--eval-manifest", default=None, help="Prediction manifest CSV of the evaluation set (image_id column).")
    predict.add_argument("--eval-ids", default=None, help="Text file with the evaluation image ids, instead of --eval-manifest.")
    predict.add_argument("--objective", choices=sorted(OBJECTIVES), default="nonempty",
                         help="What the operating point maximises on the development images. nonempty (default): F1 "
                              "where the pseudo-reference is not empty. all: F1 over every image, which rewards "
                              "abstaining where the reference is empty.")
    predict.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    predict.add_argument("--max-nodes", type=int, nargs="+", default=list(MAX_NODES))
    predict.add_argument("--min-dev-images", type=int, default=500)
    predict.add_argument("--n-boot", type=int, default=10000)
    predict.add_argument("--seed", type=int, default=0)
    predict.add_argument("--output-dir", required=True)
    predict.set_defaults(run=run_predict)

    args = parser.parse_args(argv)
    csv.field_size_limit(sys.maxsize)
    args.run(args)


if __name__ == "__main__":
    main()
