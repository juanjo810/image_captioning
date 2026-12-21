"""Analyse the human plausibility study.

Inputs are the CSV files exported by the annotation page (one per annotator)
and the private key written by ``build_plausibility_pool.py``. The script
reports:

- per annotator: images completed, time, distribution of answers;
- inter-annotator agreement: Krippendorff's alpha (ordinal on the four-level
  plausibility scale, nominal on its two binary readings and on object
  presence), with a bootstrap CI over images;
- a consensus label per item by strict majority of the annotators who rated it;
- per system, against that consensus: F1, human-validated precision, recall
  over the pool, evidence fidelity and the reasons given for implausible
  sounds, with bootstrap CIs over images. The pseudo-reference and the random
  sounds are scored the same way, as "pseudo_reference" and "random_baseline";
- paired differences between systems on the images both have a prediction for;
- for sounds with cited evidence, whether the evidence is in the image and
  whether the sound is plausible, which separates perception errors from rules
  that over-generate;
- the same precision broken down by the scene group of the sampling strata;
- when the study has scene labels: for each scene source (Places365
  classifiers, VLMs), the share of its labels judged right, with paired
  differences, and whether the automatic scene consistency separates the
  labels judged right from those judged wrong;
- per AudioSet node: how often it is judged plausible when it is in the pool;
- optionally, how the automatic score against pseudo-references relates to the
  score against human judgement, per image and across systems;
- every item the annotators disagree on, for the pilot review.

Two readings of "plausible" are always reported: *strict* (answer "Sí") and
*lenient* ("Sí" or "Posible").

The annotators need not have rated the same images. When some annotators do the
whole study and others share a further rating by doing one part each (see
``split_plausibility_study.py``), every item is decided by the majority of the
ratings it has, and the summary says how many images have two, three or more.

Systems outside the pool. With a key extended by ``extend_plausibility_pool.py``
some annotators also judged the sounds proposed only by external systems. Those
sounds are not part of the pool of the original systems: they are left out of
the coverage, the F1 and the agreement of the study, which stay exactly as they
would be without the extension, and they are used only to score the external
systems, in a table of their own (share of their sounds that is judged,
precision on the judged ones with its two bounds, coverage of the original
pool). An added sound counts as judged when at least ``--min-ratings-extra``
annotators rated it.

Two secondary analyses, fixed in the protocol before annotation:

- Rules kept and rules left out. Rule execution in code returns every rule the
  visual terms satisfy; the model, given the same terms and the rule table,
  returns some of them. The sounds of the satisfied rules are split into those
  the model also returned (kept) and those it left out (omitted), and the share
  judged plausible is compared between the two groups. All of them are in the
  pool, because rule execution in code is one of its systems.
- Precision by type of rule: a single term, one of several alternative terms,
  or a conjunction of terms, as the repository executes the table.

Rankers. For a system that scores every sound of the vocabulary (``--scores``),
the script reports whether the score orders the sounds of the pool as the
annotators judged them: per image, the AUC of the score between the sounds
judged plausible and those judged not plausible, averaged over the images that
have both. The rule was fixed in the protocol before annotation for systems
outside the pool.

Recall is computed over the pool: every sound some system or the
pseudo-reference proposed for the image, plus the random ones. Plausible sounds
nobody proposed are not in the pool, so this recall is an upper bound of the
true one.

Example::

    python -m scripts.evaluation.analyze_plausibility \\
      --annotations outputs/plausibility_study/results/plausibility_v1_main_*.csv \\
      --key outputs/plausibility_study/key_main.json \\
      --per-image outputs/final_metrics/stats_3000/audioset_per_image.csv \\
      --output-dir outputs/plausibility_study/analysis_main
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.evaluation.bootstrap_stats import _fmt, holm, percentile_ci, sign_flip_pvalue, write_csv


PLAUS_LEVELS = [1, 2, 3, 4]
SEEN_LEVELS = ["yes", "no", "unsure"]
PLACE_LEVELS = ["yes", "partly", "no"]
# Scene labels: two per-image indicators over the images where the source has a
# judged label.
SCENE_METRICS = {"accuracy_strict": ("ok_str", "has"), "accuracy_lenient": ("ok_len", "has")}
REASON_LABELS = {"absent": "no source", "inactive": "source inactive", "place": "does not fit the place", "other": "other"}
EXTRA_SYSTEMS = ("pseudo_reference", "random_baseline")

# Every metric is a ratio of two per-image sums, so one bootstrap over images
# serves them all. The two F1 are means over images (denominator: images the
# system has a prediction for), with the convention of the automatic metric.
METRICS = {
    "f1_human_lenient": ("f1_len", "has"),
    "f1_human_strict": ("f1_str", "has"),
    "precision_lenient": ("tp_len", "n_pred"),
    "precision_strict": ("tp_str", "n_pred"),
    "recall_pool_lenient": ("tp_len", "pool_len"),
    "recall_pool_strict": ("tp_str", "pool_str"),
    "evidence_fidelity": ("faithful", "with_evidence"),
    "cited_terms_present": ("terms_present", "terms"),
}
COMPARE_METRICS = ("f1_human_lenient", "precision_lenient", "precision_strict", "recall_pool_lenient", "evidence_fidelity")
# Systems outside the pool (extended key). "n_all" counts every predicted sound,
# "n_pred" the judged ones; the bounds count the unjudged ones as implausible
# (lower) or plausible (upper). The pool is the original one.
EXTERNAL_METRICS = {
    "judged_share": ("n_pred", "n_all"),
    "precision_lenient": ("tp_len", "n_pred"),
    "precision_lenient_lower": ("tp_len", "n_all"),
    "precision_lenient_upper": ("tp_len_upper", "n_all"),
    "precision_strict": ("tp_str", "n_pred"),
    "recall_original_pool_lenient": ("tp_pool_len", "pool_len"),
    "evidence_fidelity": ("faithful", "with_evidence"),
    "plausible_sounds_per_image": ("tp_len", "has"),
    "plausible_sounds_outside_pool_per_image": ("tp_new_len", "has"),
}
# Secondary analyses fixed before annotation (docs/plausibility_study.md).
# Rules kept and left out: for each model, the system that executes the rules in
# code and the one where the model executes them, on the same visual terms.
RULE_EXECUTION_PAIRS = (("gemma", "gemma_deterministic", "gemma_vlm_rules"),
                        ("qwen", "qwen_deterministic", "qwen_vlm_rules"))
RULE_TYPES = ("single_term", "alternatives", "conjunction")
RULE_METRICS = {
    "precision_lenient": ("tp_len", "n"),
    "precision_strict": ("tp_str", "n"),
    "precision_lenient_evidence_seen": ("tp_len_seen", "n_seen"),
}
# A group with fewer sounds than this is reported with its count and not interpreted.
MIN_SOUNDS_TO_INTERPRET = 30
# The comparisons of the automatic evaluation; those naming a system that is
# not in the key are skipped.
DEFAULT_COMPARISONS = [
    ("qwen_deterministic", "owlv2"), ("gemma_deterministic", "owlv2"),
    ("qwen_deterministic", "gemma_deterministic"), ("owlv2", "grounding_dino"),
    ("qwen_vlm_rules", "qwen_deterministic"), ("gemma_vlm_rules", "gemma_deterministic"),
    ("qwen_vlm_free", "qwen_vlm_rules"), ("gemma_vlm_free", "gemma_vlm_rules"),
]


# ---------------------------------------------------------------------------
# Krippendorff's alpha
# ---------------------------------------------------------------------------


def coincidence_matrix(units: list[list[Any]], categories: list[Any]) -> np.ndarray:
    """Coincidence matrix of Krippendorff's alpha. Units with fewer than two
    ratings contribute nothing."""
    index = {c: i for i, c in enumerate(categories)}
    o = np.zeros((len(categories), len(categories)))
    for ratings in units:
        m = len(ratings)
        if m < 2:
            continue
        counts = Counter(ratings)
        for c, nc in counts.items():
            for k, nk in counts.items():
                pairs = nc * (nc - 1) if c == k else nc * nk
                o[index[c], index[k]] += pairs / (m - 1)
    return o


def alpha_from_coincidences(o: np.ndarray, level: str) -> float | None:
    """alpha = 1 - D_o / D_e, with the nominal or ordinal difference function
    (Krippendorff, 2011, "Computing Krippendorff's Alpha-Reliability")."""
    n_c = o.sum(axis=1)
    n = n_c.sum()
    k = len(n_c)
    if n <= 1:
        return None
    delta = np.zeros((k, k))
    for c in range(k):
        for g in range(k):
            if c == g:
                continue
            if level == "nominal":
                delta[c, g] = 1.0
            else:  # ordinal
                lo, hi = min(c, g), max(c, g)
                delta[c, g] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2.0) ** 2
    d_o = (o * delta).sum() / n
    d_e = (np.outer(n_c, n_c) * delta).sum() / (n * (n - 1))
    if d_e == 0:
        return None      # every rating in the same category: alpha is undefined
    return float(1.0 - d_o / d_e)


def alpha_with_ci(
    units_by_image: dict[str, list[list[Any]]], categories: list[Any], level: str,
    n_boot: int, ci: float, rng: np.random.Generator,
) -> dict[str, Any]:
    images = sorted(units_by_image)
    per_image = np.stack([coincidence_matrix(units_by_image[i], categories) for i in images]) if images else np.zeros((0, 1, 1))
    n_units = sum(1 for i in images for u in units_by_image[i] if len(u) >= 2)
    full = sum(1 for i in images for u in units_by_image[i] if len(u) >= 2 and len(set(u)) == 1)
    out: dict[str, Any] = {"n_units": n_units, "share_unanimous": full / n_units if n_units else None, "alpha": None}
    if not n_units:
        return out
    out["alpha"] = alpha_from_coincidences(per_image.sum(axis=0), level)
    boots = []
    for _ in range(n_boot):
        value = alpha_from_coincidences(per_image[rng.integers(0, len(images), len(images))].sum(axis=0), level)
        if value is not None:
            boots.append(value)
    if boots:
        out["ci_low"], out["ci_high"] = percentile_ci(np.asarray(boots), ci)
    return out


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def majority(votes: list[bool], tie_value: bool = False) -> tuple[bool, bool]:
    """(outcome, is_tie). A strict majority decides; a tie takes ``tie_value``.
    With two annotators a tie is a disagreement: ``tie_value=False`` means both
    must say yes, ``tie_value=True`` means one is enough."""
    yes = sum(votes)
    if yes * 2 == len(votes):
        return tie_value, True
    return yes * 2 > len(votes), False


def auc(positive: np.ndarray, negative: np.ndarray) -> float | None:
    """Probability that a positive case scores above a negative one (ties
    count half). 0.5 means the score does not separate the two groups."""
    if len(positive) == 0 or len(negative) == 0:
        return None
    greater = (positive[:, None] > negative[None, :]).sum()
    equal = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(positive) * len(negative)))


def set_f1(pred: set[str], ref: set[str]) -> float:
    """Same convention as the automatic metric: both empty -> 1, one empty -> 0."""
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    tp = len(pred & ref)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(pred), tp / len(ref)
    return 2 * precision * recall / (precision + recall)


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    def ranks(values: list[float]) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        r = np.empty(len(values))
        sorted_values = np.asarray(values)[order]
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def rule_types(path: str | None = None) -> dict[str, str]:
    """Type of the rule of each node of the table, as the repository executes it
    (``all_of`` of ``metrics.audioset_leaf_vocab``, term aliases included): one
    term, one of several alternative terms, or a conjunction of groups."""
    from metrics.audioset_leaf_vocab import audioset_leaf_rules

    types: dict[str, str] = {}
    for rule in audioset_leaf_rules(path):
        if len(rule.all_of) >= 2:
            types[rule.id] = "conjunction"
        else:
            types[rule.id] = "single_term" if len(rule.all_of[0]) == 1 else "alternatives"
    return types


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", nargs="+", required=True, help="CSV files exported by the annotation page.")
    parser.add_argument("--key", required=True, help="key_main.json or key_pilot.json from build_plausibility_pool.py.")
    parser.add_argument("--per-image", default=None,
                        help="Optional AudioSet per-image CSV, to relate the automatic score to the human one.")
    parser.add_argument("--scene-per-image", default=None,
                        help="Optional scene per-image CSV, to relate the automatic scene consistency to the human "
                             "judgement of the scene label.")
    parser.add_argument("--scene-metric", default="gt_entity_scene_consistency",
                        help="Column of --scene-per-image to compare with the human judgement.")
    parser.add_argument("--min-annotators", type=int, default=2,
                        help="An image enters the consensus when at least this many annotators completed it. With a "
                             "third rating shared between part annotators, 3 keeps only the images that have it.")
    parser.add_argument("--min-ratings-extra", type=int, default=2,
                        help="Extended key only. A sound or visual term added for the external systems counts as judged "
                             "when at least this many annotators rated it; otherwise it stays unjudged.")
    parser.add_argument("--agreement-only", action="store_true",
                        help="Report only the annotators, their agreement and the items they disagree on. Nothing that "
                             "depends on which system proposed what is computed. Use it for the pilot and for any look "
                             "at the data while annotation is under way, above all when an annotator runs the analysis.")
    parser.add_argument("--ties", choices=("negative", "positive"), default="negative",
                        help="What a tie means. negative (default): not plausible / not present / not correct, so with "
                             "two annotators both must agree. positive: the opposite, so one is enough. Run both to "
                             "see how much the results depend on the items the annotators disagree on.")
    parser.add_argument("--compare", action="append", default=[], metavar="A:B",
                        help="Paired comparison A - B between two systems of the key (or pseudo_reference, "
                             "random_baseline). Repeatable. Default: the comparisons of the automatic evaluation.")
    parser.add_argument("--rules", default=None,
                        help="Rule table, to class each sound by the type of its rule. Default: the table of the repository.")
    parser.add_argument("--scores", action="append", default=[], metavar="NAME=FILE",
                        help="Scores of a system that scores every sound of the vocabulary: an .npz with image_ids, "
                             "node_ids and a matrix named scores or cosine, images x sounds, higher = more likely "
                             "(scores.npz of run_clip_zeroshot.py). Reports the AUC of the score, per image, between the "
                             "sounds of the pool judged plausible and those judged not plausible. Repeatable.")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    csv.field_size_limit(sys.maxsize)
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    key_images: dict[str, Any] = key["images"]
    systems = list(key["systems"]) + list(EXTRA_SYSTEMS)
    # Extended key: systems outside the pool and the items added for them.
    external_systems = list(key.get("extra_systems") or {})
    added = {"sound": {i: set(info.get("extra_sounds") or []) for i, info in key_images.items()},
             "object": {i: set(info.get("extra_objects") or []) for i, info in key_images.items()},
             "scene": {}}
    rng = np.random.default_rng(args.seed)
    rng_added = np.random.default_rng([args.seed, 1])

    # ---- load annotations ---------------------------------------------------
    # ratings[kind][image][item][annotator] = answer ; reasons[image][item][annotator] = reason
    ratings: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        kind: defaultdict(lambda: defaultdict(dict)) for kind in ("sound", "object", "scene")}
    reasons: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    names: dict[str, str] = {}
    done: dict[str, set[str]] = defaultdict(set)            # annotator -> images completed
    seconds: dict[str, dict[str, float]] = defaultdict(dict)
    skipped_other_study = 0
    for path in args.annotations:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["study_id"] != key["study_id"]:
                    skipped_other_study += 1
                    continue
                annotator, image_id = row["annotator"], row["image_id"]
                if image_id not in key_images or row.get("image_done") != "1":
                    continue                                  # only images the annotator finished
                done[annotator].add(image_id)
                seconds[annotator][image_id] = float(row.get("image_seconds") or 0)
                names[row["item_id"]] = row["item_name"]
                if row["kind"] == "sound":
                    answer = int(row["answer"])
                    ratings["sound"][image_id][row["item_id"]][annotator] = answer
                    # A reason only counts with "Improbable"/"No": the page keeps the old
                    # one if the annotator later changes the answer to "Sí"/"Posible".
                    if row.get("reason") and answer >= 3:
                        reasons[image_id][row["item_id"]][annotator] = row["reason"]
                elif row["kind"] in ("object", "scene"):
                    ratings[row["kind"]][image_id][row["item_id"]][annotator] = row["answer"]
    if not done:
        raise SystemExit(f"No annotation row matches study {key['study_id']!r} "
                         f"({skipped_other_study} rows belong to another study).")
    annotators = sorted(done)

    # The key must know every item that was judged: answers given on an extended
    # page and analysed with the original key would count the added sounds as
    # part of the pool of the study.
    unknown_items = []
    for image_id, info in key_images.items():
        known_sounds = set(info["reference_nodes"]) | set(info["random_sounds"]) | added["sound"][image_id]
        known_objects = set(info.get("random_objects") or []) | added["object"][image_id]
        for system in info["systems"].values():
            known_sounds |= set(system["nodes"])
            for evidence in system["nodes"].values():
                known_objects |= set(evidence)
        unknown_items += [(image_id, "sound", i) for i in ratings["sound"].get(image_id, {}) if i not in known_sounds]
        unknown_items += [(image_id, "object", i) for i in ratings["object"].get(image_id, {}) if i not in known_objects]
    if unknown_items:
        raise SystemExit(f"STOP: the annotations hold {len(unknown_items)} items that {args.key} does not know, e.g. "
                         f"{unknown_items[:3]}. They come from an extended page: use the extended key "
                         "(key_main_plus.json) for every annotation of this study.")

    # ---- per annotator ------------------------------------------------------
    # Counts and answer shares are over the items of the study, so annotators who
    # used an extended page stay comparable with those who did not.
    annotator_rows = []
    for a in annotators:
        def answers(kind: str, extra: bool = False) -> list[Any]:
            return [r[a] for img, items in ratings[kind].items() for item_id, r in items.items()
                    if a in r and (item_id in added[kind].get(img, ())) == extra]

        sound_answers, object_answers, scene_answers = answers("sound"), answers("object"), answers("scene")
        secs = list(seconds[a].values())
        annotator_rows.append({
            "annotator": a, "images_done": len(done[a]), "sound_judgements": len(sound_answers),
            "object_checks": len(object_answers), "scene_labels": len(scene_answers),
            "added_sound_judgements": len(answers("sound", True)), "added_object_checks": len(answers("object", True)),
            "hours": sum(secs) / 3600,
            "median_seconds_per_image": statistics.median(secs) if secs else None,
            **{f"share_answer_{lvl}": sound_answers.count(lvl) / len(sound_answers) if sound_answers else None for lvl in PLAUS_LEVELS},
            "share_object_yes": object_answers.count("yes") / len(object_answers) if object_answers else None,
        })

    # ---- agreement ----------------------------------------------------------
    def units(kind: str, transform, extra: bool = False) -> dict[str, list[list[Any]]]:
        """Ratings per item, by image: the items of the study, or (extra) those added for the external systems."""
        return {img: [[transform(v) for v in item.values()] for item_id, item in items.items()
                      if (item_id in added[kind].get(img, ())) == extra]
                for img, items in ratings[kind].items()}

    agreement_rows = []
    has_scenes = any(ratings["scene"].values())
    for label, kind, transform, cats, level in (
        ("sounds: 4-level scale (ordinal)", "sound", lambda v: v, PLAUS_LEVELS, "ordinal"),
        ("sounds: lenient (Sí/Posible vs rest)", "sound", lambda v: v <= 2, [True, False], "nominal"),
        ("sounds: strict (Sí vs rest)", "sound", lambda v: v == 1, [True, False], "nominal"),
        ("objects: yes / no / unsure", "object", lambda v: v, SEEN_LEVELS, "nominal"),
        ("objects: yes vs rest", "object", lambda v: v == "yes", [True, False], "nominal"),
        ("places: Sí / En parte / No (ordinal)", "scene", lambda v: v, PLACE_LEVELS, "ordinal"),
        ("places: lenient (Sí/En parte vs No)", "scene", lambda v: v != "no", [True, False], "nominal"),
        ("places: strict (Sí vs rest)", "scene", lambda v: v == "yes", [True, False], "nominal"),
    ):
        if kind == "scene" and not has_scenes:
            continue
        result = alpha_with_ci(units(kind, transform), cats, level, min(args.n_boot, 2000), args.ci, rng)
        agreement_rows.append({"measure": label, "level": level, **result})
    if external_systems:                                      # the added items, apart: they are not part of the study's pool
        for label, kind, transform, cats, level in (
            ("added sounds: 4-level scale (ordinal)", "sound", lambda v: v, PLAUS_LEVELS, "ordinal"),
            ("added sounds: lenient (Sí/Posible vs rest)", "sound", lambda v: v <= 2, [True, False], "nominal"),
            ("added visual terms: yes vs rest", "object", lambda v: v == "yes", [True, False], "nominal"),
        ):
            # A generator of their own, so the figures of the study do not depend on whether the key is extended.
            result = alpha_with_ci(units(kind, transform, extra=True), cats, level, min(args.n_boot, 2000), args.ci, rng_added)
            agreement_rows.append({"measure": label, "level": level, **result})
    if len(annotators) > 2:                                   # one row per pair, to spot an annotator who reads the scale differently
        for i, first in enumerate(annotators):
            for second in annotators[i + 1:]:
                pair_units = {img: [[item[x] for x in (first, second) if x in item] for item_id, item in items.items()
                                    if item_id not in added["sound"].get(img, ())]
                              for img, items in ratings["sound"].items()}
                result = alpha_with_ci(pair_units, PLAUS_LEVELS, "ordinal", min(args.n_boot, 1000), args.ci, rng)
                if result["n_units"]:                         # annotators of different parts share no image
                    agreement_rows.append({"measure": f"sounds: 4-level scale, {first} vs {second}", "level": "ordinal", **result})

    # ---- consensus ----------------------------------------------------------
    images = sorted(i for i in key_images if sum(1 for a in annotators if i in done[a]) >= args.min_annotators)
    if not images:
        raise SystemExit(f"No image was completed by at least {args.min_annotators} annotators yet. "
                         "For a single annotator use --min-annotators 1.")
    # How many annotators completed each image: with a third rating shared between
    # part annotators, or an annotator who did not finish, it is not the same for all.
    n_complete = Counter(sum(1 for a in annotators if i in done[a]) for i in images)
    coverage_text = ", ".join(f"{n} with {k}" for k, n in sorted(n_complete.items()))
    lenient: dict[str, dict[str, bool]] = {}
    strict: dict[str, dict[str, bool]] = {}
    present: dict[str, dict[str, bool]] = {}
    place_strict: dict[str, dict[str, bool]] = {}
    place_lenient: dict[str, dict[str, bool]] = {}
    consensus_rows, disagreement_rows = [], []
    # Whether each disagreement row is an added item. With annotators on the original
    # page those rows have an empty column, which would show which items were added.
    disagreement_is_added: list[bool] = []
    ties = Counter()
    ratings_of_added = {"sound": Counter(), "object": Counter()}      # number of ratings -> added items
    tie_value = args.ties == "positive"
    for image_id in images:
        lenient[image_id], strict[image_id], present[image_id] = {}, {}, {}
        place_strict[image_id], place_lenient[image_id] = {}, {}
        for label, by_annotator in ratings["scene"][image_id].items():
            values = list(by_annotator.values())
            place_strict[image_id][label], tie_s = majority([v == "yes" for v in values], tie_value)
            place_lenient[image_id][label], tie_l = majority([v != "no" for v in values], tie_value)
            ties["scene_strict"] += tie_s
            ties["scene_lenient"] += tie_l
            consensus_rows.append({
                "image_id": image_id, "kind": "scene", "item_id": label, "item_name": label, "n_ratings": len(values),
                "correct_strict": int(place_strict[image_id][label]), "correct_lenient": int(place_lenient[image_id][label]),
                "tie_strict": int(tie_s), "in_original_pool": 1,
                **{f"rating_{a}": by_annotator.get(a, "") for a in annotators},
            })
            if len(set(values)) > 1:
                disagreement_is_added.append(False)
                disagreement_rows.append({"image_id": image_id, "kind": "scene", "item": label,
                                          **{a: by_annotator.get(a, "") for a in annotators}})
        for item_id, by_annotator in ratings["sound"][image_id].items():
            values = list(by_annotator.values())
            is_added = item_id in added["sound"].get(image_id, ())
            if is_added:
                ratings_of_added["sound"][len(values)] += 1
                if len(values) < args.min_ratings_extra:
                    continue                                  # too few ratings: it stays unjudged
            prefix = "added_" if is_added else ""
            lenient[image_id][item_id], tie_l = majority([v <= 2 for v in values], tie_value)
            strict[image_id][item_id], tie_s = majority([v == 1 for v in values], tie_value)
            ties[prefix + "sound_lenient"] += tie_l
            ties[prefix + "sound_strict"] += tie_s
            given = [reasons[image_id][item_id][a] for a in by_annotator if a in reasons[image_id][item_id]]
            top = Counter(given).most_common(2)
            reason = "" if not top else ("mixed" if len(top) > 1 and top[0][1] == top[1][1] else top[0][0])
            consensus_rows.append({
                "image_id": image_id, "kind": "sound", "item_id": item_id, "item_name": names.get(item_id, item_id),
                "n_ratings": len(values), "mean_rating": float(np.mean(values)),
                "plausible_lenient": int(lenient[image_id][item_id]), "plausible_strict": int(strict[image_id][item_id]),
                "tie_lenient": int(tie_l), "main_reason": reason, "in_original_pool": int(not is_added),
                **{f"rating_{a}": by_annotator.get(a, "") for a in annotators},
            })
            if len({v <= 2 for v in values}) > 1:
                disagreement_is_added.append(is_added)
                disagreement_rows.append({"image_id": image_id, "kind": "sound", "item": names.get(item_id, item_id),
                                          **{a: by_annotator.get(a, "") for a in annotators},
                                          **{f"{a}_reason": reasons[image_id][item_id].get(a, "") for a in annotators}})
        for term, by_annotator in ratings["object"][image_id].items():
            values = list(by_annotator.values())
            is_added = term in added["object"].get(image_id, ())
            if is_added:
                ratings_of_added["object"][len(values)] += 1
                if len(values) < args.min_ratings_extra:
                    continue
            present[image_id][term], tie_o = majority([v == "yes" for v in values], tie_value)
            ties["added_object" if is_added else "object"] += tie_o
            consensus_rows.append({
                "image_id": image_id, "kind": "object", "item_id": term, "item_name": term, "n_ratings": len(values),
                "present": int(present[image_id][term]), "tie_present": int(tie_o), "in_original_pool": int(not is_added),
                **{f"rating_{a}": by_annotator.get(a, "") for a in annotators},
            })
            if len({v == "yes" for v in values}) > 1:
                disagreement_is_added.append(is_added)
                disagreement_rows.append({"image_id": image_id, "kind": "object", "item": term,
                                          **{a: by_annotator.get(a, "") for a in annotators}})

    if args.agreement_only:
        # While annotation is under way the coordinator is an annotator too: the list
        # holds only the items of the study, so it does not tell the added ones apart.
        disagreement_rows = [row for row, is_added in zip(disagreement_rows, disagreement_is_added) if not is_added]

    pct = int(round(args.ci * 100))
    disagreement_note = (f"\n{len(disagreement_rows)} items where annotators disagree (lenient reading of a sound, presence "
                         "of an object, or a place label) are listed in `disagreements.csv`.")
    if args.agreement_only and external_systems:
        disagreement_note += " Items added for systems outside the pool are not listed."

    def intro_lines() -> list[str]:
        """Header, annotators and agreement: what can be reported without knowing
        which system proposed each item."""
        lines = [f"# Human plausibility study: {key['study_id']}\n"]
        tie_text = ("a tie counts as plausible / present / correct, so with two annotators one is enough" if tie_value
                    else "a tie counts as not plausible / not present / not correct, so with two annotators both must agree")
        lines.append(f"Annotators: {len(annotators)} ({', '.join(annotators)}). Images with at least {args.min_annotators} "
                     f"complete annotations: {len(images)} of {len(key_images)} ({coverage_text}). "
                     f"Consensus by strict majority of the ratings each item has; {tie_text} "
                     f"(`--ties {args.ties}`). Ties: {ties['sound_lenient']} sounds on the lenient reading, "
                     f"{ties['sound_strict']} on the strict one, {ties['object']} objects"
                     + (f", {ties['scene_strict']} place labels" if has_scenes else "")
                     + f". CIs: {pct}% bootstrap over images, B = {args.n_boot}.\n")
        if external_systems:
            by_count = ", ".join(f"{n} with {k}" for k, n in sorted(ratings_of_added["sound"].items())) or "none rated yet"
            lines.append(f"Extended key: sounds and visual terms were added for {len(external_systems)} systems outside the "
                         f"pool. They are left out of every figure of the study and scored apart. Added sounds on these "
                         f"images by number of ratings: {by_count}; with fewer than {args.min_ratings_extra} they stay "
                         f"unjudged. Ties among the judged ones: {ties['added_sound_lenient']} on the lenient reading, "
                         f"{ties['added_sound_strict']} on the strict one, {ties['added_object']} visual terms.\n")
        lines.append("## Annotators\n")
        lines.append("| annotator | images | sound judgements | object checks | place labels | hours | median s/image | Sí | Posible | Improbable | No | objects seen |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in annotator_rows:
            lines.append("| " + " | ".join([
                r["annotator"], str(r["images_done"]), str(r["sound_judgements"]), str(r["object_checks"]), str(r["scene_labels"]),
                _fmt(r["hours"], 1), _fmt(r["median_seconds_per_image"], 0),
                *[f"{r[f'share_answer_{lvl}']:.0%}" if r[f"share_answer_{lvl}"] is not None else "—" for lvl in PLAUS_LEVELS],
                f"{r['share_object_yes']:.0%}" if r["share_object_yes"] is not None else "—",
            ]) + " |")
        lines.append("\n## Agreement (Krippendorff's alpha)\n")
        lines.append(f"| measure | items rated by 2+ | unanimous | alpha | {pct}% CI |")
        lines.append("|---|---|---|---|---|")
        for r in agreement_rows:
            ci_text = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]" if r.get("ci_low") is not None else "—"
            lines.append("| " + " | ".join([
                r["measure"], str(r["n_units"]), f"{r['share_unanimous']:.0%}" if r["share_unanimous"] is not None else "—",
                _fmt(r["alpha"]), ci_text]) + " |")
        return lines

    if args.agreement_only:
        # For the pilot and for any look at the data while annotation is under way:
        # nothing here depends on which system proposed what.
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(annotator_rows, out / "annotators.csv")
        write_csv(agreement_rows, out / "agreement.csv")
        if disagreement_rows:
            write_csv(disagreement_rows, out / "disagreements.csv")
        lines = intro_lines()
        lines.append("\nAgreement only (`--agreement-only`): no table that depends on which system proposed each item was computed.")
        if disagreement_rows:
            lines.append(disagreement_note)
        summary = "\n".join(lines) + "\n"
        (out / "summary.md").write_text(summary, encoding="utf-8")
        print(summary)
        print(f"[OK] written to {out}")
        return

    # ---- per system ---------------------------------------------------------
    def predicted(image_id: str, system: str) -> dict[str, list[str]]:
        info = key_images[image_id]
        if system == "pseudo_reference":
            return {n: [] for n in info["reference_nodes"]}
        if system == "random_baseline":
            return {n: [] for n in info["random_sounds"]}
        return info["systems"][system]["nodes"]

    n_img = len(images)
    cols = ("has", "n_pred", "tp_len", "tp_str", "pool_len", "pool_str", "f1_len", "f1_str",
            "with_evidence", "faithful", "terms", "terms_present", "unjudged",
            "pl_seen", "pl_unseen", "impl_seen", "impl_unseen")
    arrays = {s: {c: np.zeros(n_img) for c in cols} for s in systems}
    reason_counts: dict[str, Counter] = {s: Counter() for s in systems}
    pool_size = np.zeros(n_img)                               # plausible sounds in the pool (lenient)
    for j, image_id in enumerate(images):
        # The pool of the study: the sounds added for external systems do not belong to it.
        outside = added["sound"].get(image_id, ())
        pool_len = {n for n, ok in lenient[image_id].items() if ok and n not in outside}
        pool_str = {n for n, ok in strict[image_id].items() if ok and n not in outside}
        pool_size[j] = len(pool_len)
        for s in systems:
            if s in key["systems"] and not key_images[image_id]["systems"][s]["has_prediction"]:
                continue                                      # failed run: the image does not count for this system
            nodes = predicted(image_id, s)
            judged = {n: ev for n, ev in nodes.items() if n in lenient[image_id]}
            a = arrays[s]
            a["has"][j] = 1
            a["unjudged"][j] = len(nodes) - len(judged)
            a["n_pred"][j] = len(judged)
            a["tp_len"][j] = sum(1 for n in judged if lenient[image_id][n])
            a["tp_str"][j] = sum(1 for n in judged if strict[image_id][n])
            a["pool_len"][j], a["pool_str"][j] = len(pool_len), len(pool_str)
            a["f1_len"][j] = set_f1(set(judged), pool_len)
            a["f1_str"][j] = set_f1(set(judged), pool_str)
            cited: set[str] = set()
            for n, evidence in judged.items():
                known = [t for t in evidence if t in present[image_id]]
                if known:
                    seen = all(present[image_id][t] for t in known)
                    a["with_evidence"][j] += 1
                    a["faithful"][j] += seen
                    a[("pl_" if lenient[image_id][n] else "impl_") + ("seen" if seen else "unseen")][j] += 1
                    cited.update(known)
                if not lenient[image_id][n]:
                    given = [reasons[image_id][n][x] for x in reasons[image_id][n]]
                    top = Counter(given).most_common(2)
                    reason_counts[s]["mixed" if len(top) > 1 and top[0][1] == top[1][1] else (top[0][0] if top else "none")] += 1
            a["terms"][j] = len(cited)
            a["terms_present"][j] = sum(1 for t in cited if present[image_id][t])

    idx = rng.integers(0, n_img, size=(args.n_boot, n_img))

    def value(a: dict[str, np.ndarray], metric: str, table: dict[str, tuple[str, str]] = METRICS) -> float | None:
        num, den = table[metric]
        return ratio(float(a[num].sum()), float(a[den].sum()))

    def samples(a: dict[str, np.ndarray], metric: str, table: dict[str, tuple[str, str]] = METRICS) -> np.ndarray:
        """Bootstrap replicates of a ratio of sums over images (NaN when the
        resample leaves the denominator empty)."""
        num, den = table[metric]
        d = a[den][idx].sum(axis=1)
        return np.where(d > 0, a[num][idx].sum(axis=1) / np.where(d > 0, d, 1.0), np.nan)

    def ci_of(values: np.ndarray) -> tuple[float | None, float | None]:
        values = values[~np.isnan(values)]
        return percentile_ci(values, args.ci) if len(values) else (None, None)

    system_rows = []
    for s in systems:
        a = arrays[s]
        row: dict[str, Any] = {"system": s, "n_images": int(a["has"].sum()),
                               "images_without_prediction_file": int(n_img - a["has"].sum()),
                               "n_predicted_sounds": int(a["n_pred"].sum())}
        for name in METRICS:
            row[name] = value(a, name)
            row[name + "_ci_low"], row[name + "_ci_high"] = ci_of(samples(a, name))
        nothing = (pool_size == 0) & (a["has"] == 1)
        row["images_nothing_plausible"] = int(nothing.sum())
        row["abstention_when_nothing_plausible"] = (None if s == "random_baseline" else
                                                    ratio(float((a["n_pred"][nothing] == 0).sum()), float(nothing.sum())))
        with_evidence = float(a["with_evidence"].sum())
        row["n_sounds_with_judged_evidence"] = int(with_evidence)
        for cell in ("pl_seen", "impl_seen", "impl_unseen", "pl_unseen"):
            row["share_" + cell] = ratio(float(a[cell].sum()), with_evidence)
        row["unjudged_predicted_sounds"] = int(a["unjudged"].sum())
        system_rows.append(row)

    # ---- systems outside the pool (extended key) ------------------------------
    # Scored on their judged sounds, with the two bounds for the unjudged ones.
    # No random numbers are drawn here, so the rest does not depend on this block.
    external_cols = ("has", "n_all", "n_pred", "tp_len", "tp_len_upper", "tp_str", "pool_len", "tp_pool_len", "tp_new_len",
                     "with_evidence", "faithful")
    external_arrays = {s: {c: np.zeros(n_img) for c in external_cols} for s in external_systems}
    for j, image_id in enumerate(images):
        outside = added["sound"].get(image_id, ())
        pool_len = {n for n, ok in lenient[image_id].items() if ok and n not in outside}
        for s in external_systems:
            entry = (key_images[image_id].get("extra_systems") or {}).get(s) or {}
            if not entry.get("has_prediction"):
                continue
            nodes = entry.get("nodes") or {}
            judged = [n for n in nodes if n in lenient[image_id]]
            plausible = {n for n in judged if lenient[image_id][n]}
            a = external_arrays[s]
            a["has"][j] = 1
            a["n_all"][j], a["n_pred"][j] = len(nodes), len(judged)
            a["tp_len"][j] = len(plausible)
            a["tp_len_upper"][j] = len(plausible) + len(nodes) - len(judged)
            a["tp_str"][j] = sum(1 for n in judged if strict[image_id][n])
            a["pool_len"][j] = len(pool_len)
            a["tp_pool_len"][j] = len(plausible & pool_len)
            a["tp_new_len"][j] = len(plausible - pool_len)
            for n in judged:
                known = [t for t in nodes[n] if t in present[image_id]]
                if known:
                    a["with_evidence"][j] += 1
                    a["faithful"][j] += all(present[image_id][t] for t in known)
    external_rows = []
    for s in external_systems:
        a = external_arrays[s]
        row = {"system": s, "target": key["extra_systems"][s], "n_images": int(a["has"].sum()),
               "n_predicted_sounds": int(a["n_all"].sum()), "n_judged_sounds": int(a["n_pred"].sum())}
        for name in EXTERNAL_METRICS:
            row[name] = value(a, name, EXTERNAL_METRICS)
            row[name + "_ci_low"], row[name + "_ci_high"] = ci_of(samples(a, name, EXTERNAL_METRICS))
        external_rows.append(row)

    # ---- secondary analyses fixed before annotation -----------------------------
    # Both use the consensus of the sounds of the study and the bootstrap drawn
    # above; no random numbers are drawn here, so the rest does not depend on them.
    rule_cols = ("n", "tp_len", "tp_str", "n_seen", "tp_len_seen")
    reason_keys = ("absent", "inactive", "place", "other", "mixed", "none")

    def count_sound(a: dict[str, np.ndarray], j: int, image_id: str, node: str, evidence: list[str],
                    reason_counter: Counter | None = None) -> None:
        plausible = lenient[image_id][node]
        a["n"][j] += 1
        a["tp_len"][j] += plausible
        a["tp_str"][j] += strict[image_id][node]
        known = [t for t in evidence if t in present[image_id]]
        if known and all(present[image_id][t] for t in known):     # every cited term was judged present
            a["n_seen"][j] += 1
            a["tp_len_seen"][j] += plausible
        if reason_counter is not None and not plausible:
            given = [reasons[image_id][node][x] for x in reasons[image_id][node]]
            top = Counter(given).most_common(2)
            reason_counter["mixed" if len(top) > 1 and top[0][1] == top[1][1] else (top[0][0] if top else "none")] += 1

    def rule_stats(a: dict[str, np.ndarray]) -> dict[str, Any]:
        stats: dict[str, Any] = {"n_sounds": int(a["n"].sum()),
                                 "too_few_to_interpret": bool(a["n"].sum() < MIN_SOUNDS_TO_INTERPRET),
                                 "n_sounds_evidence_seen": int(a["n_seen"].sum())}
        for name in RULE_METRICS:
            stats[name] = value(a, name, RULE_METRICS)
            stats[name + "_ci_low"], stats[name + "_ci_high"] = ci_of(samples(a, name, RULE_METRICS))
        return stats

    rule_difference_rows = []

    def add_differences(analysis: str, system: str, label_a: str, label_b: str,
                        a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
        """A - B on the same images: both groups are resampled together."""
        for metric, (_, den) in RULE_METRICS.items():
            va, vb = value(a, metric, RULE_METRICS), value(b, metric, RULE_METRICS)
            row = {"analysis": analysis, "system": system, "group_a": label_a, "group_b": label_b, "metric": metric,
                   "n_a": int(a[den].sum()), "n_b": int(b[den].sum()), "value_a": va, "value_b": vb,
                   "diff": None, "ci_low": None, "ci_high": None, "ci_excludes_zero": None,
                   "too_few_to_interpret": bool(min(a[den].sum(), b[den].sum()) < MIN_SOUNDS_TO_INTERPRET)}
            if va is not None and vb is not None:
                low, high = ci_of(samples(a, metric, RULE_METRICS) - samples(b, metric, RULE_METRICS))
                row.update({"diff": va - vb, "ci_low": low, "ci_high": high,
                            "ci_excludes_zero": None if low is None else bool(low > 0 or high < 0)})
            rule_difference_rows.append(row)

    # Rules the model kept and rules it left out. Same visual terms, same rules:
    # the code returns every satisfied rule, the model returns some of them.
    omission_groups = ("kept", "omitted", "added")
    omission_pairs = [pair for pair in RULE_EXECUTION_PAIRS if pair[1] in key["systems"] and pair[2] in key["systems"]]
    omission_arrays = {(m, g): {c: np.zeros(n_img) for c in rule_cols} for m, _, _ in omission_pairs for g in omission_groups}
    omission_reasons = {(m, g): Counter() for m, _, _ in omission_pairs for g in omission_groups}
    omission_images = Counter()
    for j, image_id in enumerate(images):
        entries = key_images[image_id]["systems"]
        for m, in_code, in_model in omission_pairs:
            if not (entries[in_code]["has_prediction"] and entries[in_model]["has_prediction"]):
                continue
            omission_images[m] += 1
            satisfied, returned = entries[in_code]["nodes"], entries[in_model]["nodes"]
            for node, evidence in satisfied.items():
                if node in lenient[image_id]:
                    group = "kept" if node in returned else "omitted"
                    count_sound(omission_arrays[(m, group)], j, image_id, node, evidence, omission_reasons[(m, group)])
            for node, evidence in returned.items():
                if node not in satisfied and node in lenient[image_id]:     # returned with no satisfied rule
                    count_sound(omission_arrays[(m, "added")], j, image_id, node, evidence, omission_reasons[(m, "added")])
    omission_rows = []
    for m, in_code, in_model in omission_pairs:
        rule_sounds = float(sum(omission_arrays[(m, g)]["n"].sum() for g in ("kept", "omitted")))
        for group in omission_groups:
            a = omission_arrays[(m, group)]
            implausible = sum(omission_reasons[(m, group)].values())
            omission_rows.append({
                "model": m, "rules_in_code": in_code, "rules_in_model": in_model, "group": group,
                "n_images": omission_images[m],
                "share_of_satisfied_rules": None if group == "added" else ratio(float(a["n"].sum()), rule_sounds),
                **rule_stats(a), "n_implausible": implausible,
                **{"reason_" + k: (omission_reasons[(m, group)][k] / implausible if implausible else None) for k in reason_keys}})
        add_differences("kept_vs_omitted", m, "kept", "omitted", omission_arrays[(m, "kept")], omission_arrays[(m, "omitted")])

    # Precision by type of rule. Every system, the pseudo-reference, and
    # "pool_proposed": each sound some system or the pseudo-reference proposed
    # for an image, counted once (the set behind nodes.csv).
    type_of = rule_types(args.rules)
    rules_per_type = Counter(type_of.values())
    type_systems = [s for s in systems if s != "random_baseline"] + ["pool_proposed"]
    type_names = RULE_TYPES + ("no_rule",)
    type_arrays = {(s, t): {c: np.zeros(n_img) for c in rule_cols} for s in type_systems for t in type_names}
    type_nodes: dict[tuple[str, str], set[str]] = defaultdict(set)
    for j, image_id in enumerate(images):
        proposed: set[str] = set()
        for s in type_systems[:-1]:
            if s in key["systems"] and not key_images[image_id]["systems"][s]["has_prediction"]:
                continue
            for node, evidence in predicted(image_id, s).items():
                if node not in lenient[image_id]:
                    continue
                kind = type_of.get(node, "no_rule")
                count_sound(type_arrays[(s, kind)], j, image_id, node, evidence)
                type_nodes[(s, kind)].add(node)
                proposed.add(node)
        for node in proposed:                                 # systems cite different evidence: none is used here
            kind = type_of.get(node, "no_rule")
            count_sound(type_arrays[("pool_proposed", kind)], j, image_id, node, [])
            type_nodes[("pool_proposed", kind)].add(node)
    type_rows = []
    for s in type_systems:
        for kind in type_names:
            a = type_arrays[(s, kind)]
            if kind == "no_rule" and not a["n"].sum():
                continue                                      # every sound of the study has a rule
            type_rows.append({"system": s, "rule_type": kind, "n_rules_in_table": rules_per_type.get(kind, 0),
                              "n_images": int((a["n"] > 0).sum()), "n_distinct_sounds": len(type_nodes[(s, kind)]),
                              **rule_stats(a)})
        add_differences("single_term_vs_conjunction", s, "single_term", "conjunction",
                        type_arrays[(s, "single_term")], type_arrays[(s, "conjunction")])

    # ---- rankers: does a score order the pooled sounds as they were judged? -----
    # For a system that scores every sound (--scores). Per image, the AUC of its
    # score between the sounds of the pool judged plausible and those judged not
    # plausible; then the mean over the images that have both. The pool is the
    # original one, so every sound has the ratings of the study. It measures how
    # the system orders candidates proposed by others, not what it would propose.
    score_metrics = {"auc_lenient": ("auc_len", "has_len"), "auc_strict": ("auc_str", "has_str")}
    score_rows = []
    for item in args.scores:
        scorer, _, path = item.partition("=")
        if not scorer or not path:
            raise SystemExit(f"--scores {item}: expected NAME=FILE")
        data = np.load(path, allow_pickle=False)
        matrix_name = next((k for k in ("scores", "cosine") if k in data.files), None)
        if matrix_name is None or "image_ids" not in data.files or "node_ids" not in data.files:
            raise SystemExit(f"--scores {item}: the file needs image_ids, node_ids and a matrix named scores or cosine")
        matrix = data[matrix_name]
        row_of = {str(i): r for r, i in enumerate(data["image_ids"])}
        col_of = {str(n): c for c, n in enumerate(data["node_ids"])}
        if matrix.shape != (len(row_of), len(col_of)):
            raise SystemExit(f"--scores {item}: the matrix is {matrix.shape}, expected {(len(row_of), len(col_of))}")
        # "pool": every sound of the study. "pool_without_random": only those some
        # system or the pseudo-reference proposed; the random ones are easy negatives.
        for pool_name in ("pool", "pool_without_random"):
            a = {c: np.zeros(n_img) for c in ("scored", "auc_len", "has_len", "auc_str", "has_str", "n_pos", "n_neg")}
            without_score = 0
            for j, image_id in enumerate(images):
                if image_id not in row_of:
                    continue
                outside = added["sound"].get(image_id, ())
                proposed = set(key_images[image_id]["reference_nodes"])
                for s in key["systems"]:
                    proposed |= set(key_images[image_id]["systems"][s]["nodes"])
                sounds = [n for n in lenient[image_id] if n not in outside and (pool_name == "pool" or n in proposed)]
                without_score += sum(1 for n in sounds if n not in col_of)
                sounds = [n for n in sounds if n in col_of]
                values = matrix[row_of[image_id], [col_of[n] for n in sounds]].astype(np.float64)
                a["scored"][j] = 1
                for reading, table in (("len", lenient), ("str", strict)):
                    plausible = np.array([bool(table[image_id][n]) for n in sounds], dtype=bool)
                    result = auc(values[plausible], values[~plausible])
                    if result is not None:                    # the image has sounds of both kinds
                        a["has_" + reading][j] = 1
                        a["auc_" + reading][j] = result
                    if reading == "len":
                        a["n_pos"][j], a["n_neg"][j] = int(plausible.sum()), int((~plausible).sum())
            row = {"scorer": scorer, "pool": pool_name, "n_images_with_scores": int(a["scored"].sum()),
                   "n_images_without_scores": int(n_img - a["scored"].sum()), "sounds_without_score": without_score,
                   "plausible_sounds_per_image": ratio(float(a["n_pos"].sum()), float(a["scored"].sum())),
                   "not_plausible_sounds_per_image": ratio(float(a["n_neg"].sum()), float(a["scored"].sum()))}
            for name, (_, has) in score_metrics.items():
                row["n_images_" + name] = int(a[has].sum())
                row[name] = value(a, name, score_metrics)
                row[name + "_ci_low"], row[name + "_ci_high"] = ci_of(samples(a, name, score_metrics))
            score_rows.append(row)

    # ---- paired comparisons -------------------------------------------------
    requested = [tuple(c.split(":", 1)) for c in args.compare] if args.compare else DEFAULT_COMPARISONS
    comparison_rows = []
    for pair in requested:
        if len(pair) != 2 or pair[0] not in arrays or pair[1] not in arrays:
            if args.compare:
                raise SystemExit(f"--compare {':'.join(pair)}: unknown system. Available: {', '.join(systems)}")
            continue
        sa, sb = pair
        both = (arrays[sa]["has"] == 1) & (arrays[sb]["has"] == 1)
        a = {c: v * both for c, v in arrays[sa].items()}
        b = {c: v * both for c, v in arrays[sb].items()}
        for metric in COMPARE_METRICS:
            va, vb = value(a, metric), value(b, metric)
            if va is None or vb is None:
                continue
            low, high = ci_of(samples(a, metric) - samples(b, metric))
            row = {"system_a": sa, "system_b": sb, "metric": metric, "n_images": int(both.sum()),
                   "value_a": va, "value_b": vb, "diff": va - vb, "ci_low": low, "ci_high": high,
                   "ci_excludes_zero": None if low is None else bool(low > 0 or high < 0), "p_sign_flip": None}
            if metric == "f1_human_lenient":                  # a mean over images: paired permutation test
                row["p_sign_flip"] = sign_flip_pvalue((a["f1_len"] - b["f1_len"])[both], 10000, rng)
            comparison_rows.append(row)
    for row, adjusted in zip(comparison_rows, holm([r["p_sign_flip"] for r in comparison_rows])):
        row["p_holm"] = adjusted

    # ---- by scene group (strata of the sample) --------------------------------
    group_of = [(key_images[i].get("strata") or {}).get("scene_group") for i in images]
    group_rows = []
    for group in sorted({g for g in group_of if g}):
        mask = np.array([g == group for g in group_of])
        for s in systems:
            a = {c: v * mask for c, v in arrays[s].items()}
            group_rows.append({"scene_group": group, "system": s, "n_images": int(a["has"].sum()),
                               "plausible_sounds_in_pool_per_image": float(pool_size[mask].mean()),
                               "n_predicted_sounds": int(a["n_pred"].sum()),
                               "precision_lenient": value(a, "precision_lenient"),
                               "recall_pool_lenient": value(a, "recall_pool_lenient"),
                               "f1_human_lenient": value(a, "f1_human_lenient")})

    # ---- scene labels: each source against the human judgement ---------------
    scene_sources = list(key.get("scene_sources") or {}) if has_scenes else []
    scene_arrays = {src: {c: np.zeros(n_img) for c in ("has", "ok_str", "ok_len")} for src in scene_sources}
    scene_unjudged = Counter()
    for j, image_id in enumerate(images):
        labels = key_images[image_id].get("scene_labels") or {}
        for src in scene_sources:
            label = labels.get(src)
            if not label:
                continue                                      # the source has no prediction for this image
            if label not in place_strict[image_id]:
                scene_unjudged[src] += 1
                continue
            a = scene_arrays[src]
            a["has"][j] = 1
            a["ok_str"][j] = place_strict[image_id][label]
            a["ok_len"][j] = place_lenient[image_id][label]
    scene_rows = []
    for src in scene_sources:
        a = scene_arrays[src]
        row = {"scene_source": src, "target": key["scene_sources"][src], "n_images": int(a["has"].sum()),
               "unjudged_labels": scene_unjudged[src]}
        for name in SCENE_METRICS:
            row[name] = value(a, name, SCENE_METRICS)
            row[name + "_ci_low"], row[name + "_ci_high"] = ci_of(samples(a, name, SCENE_METRICS))
        scene_rows.append(row)
    scene_comparison_rows = []
    for i, sa in enumerate(scene_sources):
        for sb in scene_sources[i + 1:]:
            both = (scene_arrays[sa]["has"] == 1) & (scene_arrays[sb]["has"] == 1)
            if not both.any():
                continue
            a = {c: v * both for c, v in scene_arrays[sa].items()}
            b = {c: v * both for c, v in scene_arrays[sb].items()}
            row = {"source_a": sa, "source_b": sb, "n_images": int(both.sum())}
            for name in SCENE_METRICS:
                low, high = ci_of(samples(a, name, SCENE_METRICS) - samples(b, name, SCENE_METRICS))
                row[name + "_diff"] = value(a, name, SCENE_METRICS) - value(b, name, SCENE_METRICS)
                row[name + "_ci_low"], row[name + "_ci_high"] = low, high
                row[name + "_ci_excludes_zero"] = None if low is None else bool(low > 0 or high < 0)
            row["p_sign_flip_strict"] = sign_flip_pvalue((a["ok_str"] - b["ok_str"])[both], 10000, rng)
            scene_comparison_rows.append(row)
    for row, adjusted in zip(scene_comparison_rows, holm([r["p_sign_flip_strict"] for r in scene_comparison_rows])):
        row["p_holm_strict"] = adjusted

    # Does the automatic scene consistency tell a right label from a wrong one?
    scene_metric_rows = []
    if args.scene_per_image and scene_sources:
        target_of = {target: src for src, target in key["scene_sources"].items()}
        automatic: dict[str, dict[str, float]] = defaultdict(dict)
        wanted = set(images)
        with open(args.scene_per_image, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src = target_of.get(f"{row['detector']}/{row['scene_model']}")
                if src and row["image_id"] in wanted and row.get(args.scene_metric) not in (None, ""):
                    automatic[src][row["image_id"]] = float(row[args.scene_metric])
        pooled: dict[str, list[tuple[float, float]]] = {"strict": [], "lenient": []}
        for src in scene_sources + ["all sources pooled"]:
            row = {"scene_source": src, "metric": args.scene_metric}
            for reading, column in (("strict", "ok_str"), ("lenient", "ok_len")):
                if src == "all sources pooled":
                    pairs = pooled[reading]
                else:
                    a = scene_arrays[src]
                    pairs = [(automatic[src][i], float(a[column][j])) for j, i in enumerate(images)
                             if a["has"][j] and i in automatic[src]]
                    pooled[reading].extend(pairs)
                right = np.array([x for x, ok in pairs if ok])
                wrong = np.array([x for x, ok in pairs if not ok])
                row[f"n_right_{reading}"], row[f"n_wrong_{reading}"] = len(right), len(wrong)
                row[f"mean_when_right_{reading}"] = float(right.mean()) if len(right) else None
                row[f"mean_when_wrong_{reading}"] = float(wrong.mean()) if len(wrong) else None
                row[f"auc_{reading}"] = auc(right, wrong)
                row[f"auc_{reading}_ci_low"] = row[f"auc_{reading}_ci_high"] = None
                if src != "all sources pooled" and len(right) and len(wrong):
                    # one pair per image, so resampling pairs is resampling images
                    scores = np.array([x for x, _ in pairs])
                    flags = np.array([bool(ok) for _, ok in pairs])
                    boots = []
                    for _ in range(min(args.n_boot, 1000)):
                        pick = rng.integers(0, len(pairs), len(pairs))
                        replicate = auc(scores[pick][flags[pick]], scores[pick][~flags[pick]])
                        if replicate is not None:
                            boots.append(replicate)
                    if boots:
                        row[f"auc_{reading}_ci_low"], row[f"auc_{reading}_ci_high"] = percentile_ci(np.asarray(boots), args.ci)
            scene_metric_rows.append(row)

    reason_rows = []
    for s in systems:
        total = sum(reason_counts[s].values())
        reason_rows.append({"system": s, "n_implausible_predicted": total,
                            **{k: (reason_counts[s][k] / total if total else None) for k in ("absent", "inactive", "place", "other", "mixed", "none")}})

    # ---- per node -----------------------------------------------------------
    by_node: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "len": 0, "str": 0, "ratings": [], "reasons": Counter()})
    for image_id in images:
        proposed = set(key_images[image_id]["reference_nodes"])
        for s in key["systems"]:
            proposed |= set(key_images[image_id]["systems"][s]["nodes"])
        for item_id, by_annotator in ratings["sound"][image_id].items():
            if item_id not in proposed:
                continue                                      # random sounds are not rule outputs
            entry = by_node[item_id]
            entry["n"] += 1
            entry["len"] += lenient[image_id][item_id]
            entry["str"] += strict[image_id][item_id]
            entry["ratings"].extend(by_annotator.values())
            entry["reasons"].update(reasons[image_id][item_id].values())
    node_rows = sorted(({
        "node_id": node_id, "name": names.get(node_id, node_id), "n_images_in_pool": e["n"],
        "share_plausible_lenient": e["len"] / e["n"], "share_plausible_strict": e["str"] / e["n"],
        "mean_rating": float(np.mean(e["ratings"])),
        "most_common_reason": (e["reasons"].most_common(1)[0][0] if e["reasons"] else ""),
    } for node_id, e in by_node.items()), key=lambda r: (-r["n_images_in_pool"], r["name"]))

    # ---- automatic score vs human score (optional) --------------------------
    relation_rows = []
    if args.per_image:
        auto: dict[str, dict[str, float]] = defaultdict(dict)
        targets = {target: name for name, target in key["systems"].items()}
        wanted = set(images)
        with open(args.per_image, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = targets.get(f"{row['detector']}/{row['scene_model']}")
                if name and row["image_id"] in wanted:
                    auto[name][row["image_id"]] = float(row["audioset_exact_node_f1"])
        for s in key["systems"]:
            pairs = [(auto[s][i], float(arrays[s]["f1_len"][j])) for j, i in enumerate(images)
                     if i in auto[s] and arrays[s]["has"][j]]
            if not pairs:
                continue
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            relation_rows.append({"system": s, "n_images": len(pairs), "mean_f1_vs_pseudo_reference": float(np.mean(xs)),
                                  "mean_f1_vs_human_lenient": float(np.mean(ys)), "spearman_per_image": spearman(xs, ys)})

    # ---- write --------------------------------------------------------------
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(annotator_rows, out / "annotators.csv")
    write_csv(agreement_rows, out / "agreement.csv")
    write_csv(consensus_rows, out / "items_consensus.csv")
    write_csv(system_rows, out / "systems.csv")
    if external_rows:
        write_csv(external_rows, out / "external_systems.csv")
    write_csv(reason_rows, out / "reasons.csv")
    write_csv(node_rows, out / "nodes.csv")
    if omission_rows:
        write_csv(omission_rows, out / "rule_omissions.csv")
    write_csv(type_rows, out / "by_rule_type.csv")
    write_csv(rule_difference_rows, out / "rule_differences.csv")
    if score_rows:
        write_csv(score_rows, out / "score_ranking.csv")
    if comparison_rows:
        write_csv(comparison_rows, out / "comparisons.csv")
    if disagreement_rows:
        write_csv(disagreement_rows, out / "disagreements.csv")
    if relation_rows:
        write_csv(relation_rows, out / "automatic_vs_human.csv")
    if group_rows:
        write_csv(group_rows, out / "by_scene_group.csv")
    if scene_rows:
        write_csv(scene_rows, out / "scene_sources.csv")
    if scene_comparison_rows:
        write_csv(scene_comparison_rows, out / "scene_comparisons.csv")
    if scene_metric_rows:
        write_csv(scene_metric_rows, out / "scene_metric_vs_human.csv")

    def with_ci(row: dict[str, Any], name: str) -> str:
        if row.get(name) is None:
            return "—"
        if row.get(name + "_ci_low") is None:
            return _fmt(row[name])
        return f"{_fmt(row[name])} [{_fmt(row[name + '_ci_low'])}, {_fmt(row[name + '_ci_high'])}]"

    lines = intro_lines()
    lines.append("\n## Systems against the human consensus\n")
    lines.append("F1 is the mean over images of the set F1 between the predicted sounds and the sounds of the pool judged "
                 "plausible (lenient reading), with the convention of the automatic metric: both empty counts 1. Precision, "
                 "recall and evidence fidelity pool all sounds of all images. Recall is over the pool, not over every "
                 "plausible sound. `pseudo_reference` scores the Visual Genome pseudo-reference as if it were a system; "
                 "`random_baseline` scores the two random sounds added to each image.\n")
    lines.append("| system | images | sounds predicted | F1 vs human | precision (lenient) | precision (strict) | "
                 "recall over pool (lenient) | evidence fidelity | abstains when nothing is plausible |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in system_rows:
        abst = (f"{r['abstention_when_nothing_plausible']:.0%} of {r['images_nothing_plausible']}"
                if r["abstention_when_nothing_plausible"] is not None else "—")
        lines.append("| " + " | ".join([
            r["system"], str(r["n_images"]), str(r["n_predicted_sounds"]), with_ci(r, "f1_human_lenient"),
            with_ci(r, "precision_lenient"), with_ci(r, "precision_strict"), with_ci(r, "recall_pool_lenient"),
            with_ci(r, "evidence_fidelity"), abst]) + " |")
    unjudged = sum(r["unjudged_predicted_sounds"] for r in system_rows)
    if unjudged:
        lines.append(f"\n_{unjudged} predicted sounds had no judgement and were left out._")

    if external_rows:
        lines.append("\n## Systems outside the pool\n")
        lines.append("These systems did not contribute to the pool. Their sounds that the pool did not have were added to "
                     "the pages of some annotators and are judged with fewer ratings than the rest. Precision is over "
                     "their judged sounds; the range counts the unjudged ones as implausible (lower) and as plausible "
                     "(upper). Coverage is over the plausible sounds of the original pool, as for the systems above. "
                     "They are not part of the paired comparisons.\n")
        lines.append("| system | images | sounds predicted | judged | precision (lenient) | range if unjudged counted | "
                     "precision (strict) | coverage of the original pool | plausible sounds per image | "
                     "of them outside the pool | evidence fidelity |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in external_rows:
            share = f"{r['judged_share']:.0%}" if r["judged_share"] is not None else "—"
            bounds = (f"{_fmt(r['precision_lenient_lower'])} – {_fmt(r['precision_lenient_upper'])}"
                      if r["precision_lenient_lower"] is not None else "—")
            lines.append("| " + " | ".join([
                f"{r['system']} ({r['target']})", str(r["n_images"]), str(r["n_predicted_sounds"]), share,
                with_ci(r, "precision_lenient"), bounds, with_ci(r, "precision_strict"),
                with_ci(r, "recall_original_pool_lenient"), _fmt(r["plausible_sounds_per_image"], 2),
                _fmt(r["plausible_sounds_outside_pool_per_image"], 2), with_ci(r, "evidence_fidelity")]) + " |")

    if score_rows:
        lines.append("\n## Does the score of a ranker order the pooled sounds as they were judged?\n")
        lines.append("For a system that scores every sound. Per image, the AUC of its score between the sounds of the "
                     "original pool judged plausible and those judged not plausible: the probability that a plausible "
                     "sound scores above one that is not (0.5 is chance). Mean over the images that have sounds of both "
                     f"kinds, {pct}% CI over images. `pool_without_random` leaves out the random sounds, which are easy "
                     "negatives. It measures how the system orders candidates proposed by others, not what it would "
                     "propose itself.\n")
        lines.append("| scorer | pool | images | AUC (lenient) | images | AUC (strict) | plausible / not plausible per image |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in score_rows:
            lines.append("| " + " | ".join([
                r["scorer"], r["pool"], str(r["n_images_auc_lenient"]), with_ci(r, "auc_lenient"),
                str(r["n_images_auc_strict"]), with_ci(r, "auc_strict"),
                f"{_fmt(r['plausible_sounds_per_image'], 1)} / {_fmt(r['not_plausible_sounds_per_image'], 1)}"]) + " |")
        missing = [r for r in score_rows if r["n_images_without_scores"] or r["sounds_without_score"]]
        if missing:
            lines.append(f"\n_{missing[0]['n_images_without_scores']} images and {missing[0]['sounds_without_score']} sounds "
                         f"of the pool have no score for `{missing[0]['scorer']}` and were left out._")

    if comparison_rows:
        lines.append("\n## Paired comparisons (A − B)\n")
        lines.append(f"Images where both systems have a prediction. Difference with its {pct}% CI; `*` marks a CI that "
                     "excludes zero. The p-value is a paired sign-flip test on F1, Holm-adjusted over the comparisons.\n")
        lines.append("| A − B | images | F1 vs human | p (Holm) | precision (lenient) | precision (strict) | "
                     "recall over pool | evidence fidelity |")
        lines.append("|---|---|---|---|---|---|---|---|")
        by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in comparison_rows:
            by_pair[(r["system_a"], r["system_b"])][r["metric"]] = r
        def diff_cell(r: dict[str, Any] | None) -> str:
            if r is None:
                return "—"
            if r["ci_low"] is None:
                return f"{r['diff']:+.3f}"
            return f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" + (" *" if r["ci_excludes_zero"] else "")
        for (sa, sb), cells in by_pair.items():
            f1 = cells.get("f1_human_lenient")
            lines.append("| " + " | ".join([
                f"{sa} − {sb}", str(next(iter(cells.values()))["n_images"]), diff_cell(f1),
                _fmt(f1["p_holm"]) if f1 else "—", diff_cell(cells.get("precision_lenient")),
                diff_cell(cells.get("precision_strict")), diff_cell(cells.get("recall_pool_lenient")),
                diff_cell(cells.get("evidence_fidelity"))]) + " |")

    lines.append("\n## Sounds with cited evidence: is the evidence in the image, is the sound plausible\n")
    lines.append("Only sounds whose cited visual terms were judged. *Implausible, evidence seen*: the object is there but "
                 "the sound is not plausible (the rule over-generates). *Implausible, evidence not seen*: the object is "
                 "not in the image (perception error). *Plausible, evidence not seen*: a plausible sound for a wrong "
                 "reason.\n")
    lines.append("| system | sounds with judged evidence | plausible, evidence seen | implausible, evidence seen | "
                 "implausible, evidence not seen | plausible, evidence not seen |")
    lines.append("|---|---|---|---|---|---|")
    for r in system_rows:
        if not r["n_sounds_with_judged_evidence"]:
            continue
        lines.append("| " + " | ".join([r["system"], str(r["n_sounds_with_judged_evidence"])] + [
            f"{r['share_' + cell]:.0%}" for cell in ("pl_seen", "impl_seen", "impl_unseen", "pl_unseen")]) + " |")

    lines.append("\n## Why predicted sounds were judged implausible (lenient reading)\n")
    lines.append("| system | implausible predicted sounds | no source | source inactive | does not fit the place | other | mixed |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in reason_rows:
        lines.append("| " + " | ".join([r["system"], str(r["n_implausible_predicted"])] + [
            f"{r[k]:.0%}" if r[k] is not None else "—" for k in ("absent", "inactive", "place", "other", "mixed")]) + " |")

    def diff_text(r: dict[str, Any] | None) -> str:
        if r is None or r["diff"] is None:
            return "—"
        if r["too_few_to_interpret"]:                         # the figures stay in rule_differences.csv, flagged
            return f"not interpreted ({min(r['n_a'], r['n_b'])} sounds in a group)"
        text = f"{r['diff']:+.3f}"
        if r["ci_low"] is not None:
            text += f" [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" + (" *" if r["ci_excludes_zero"] else "")
        return text

    rule_diff = {(r["analysis"], r["system"], r["metric"]): r for r in rule_difference_rows}
    if omission_rows:
        lines.append("\n## Rules the model kept and rules it left out\n")
        lines.append("Secondary analysis fixed before annotation. Rule execution in code returns every rule that the visual "
                     "terms satisfy; the model, given the same terms and the rule table, returns some of them. *Kept*: "
                     "sounds of satisfied rules that the model also returned. *Omitted*: those it left out. *Added*: "
                     "sounds the model returned with no satisfied rule. Share of each group judged plausible; *evidence "
                     "seen* keeps the sounds whose cited terms were all judged present in the image.\n")
        lines.append("| model | group | sounds | share of the satisfied rules | plausible (lenient) | plausible (strict) | "
                     "plausible (lenient), evidence seen | implausible | of them, source inactive |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in omission_rows:
            lines.append("| " + " | ".join([
                r["model"], r["group"], str(r["n_sounds"]),
                f"{r['share_of_satisfied_rules']:.0%}" if r["share_of_satisfied_rules"] is not None else "—",
                with_ci(r, "precision_lenient"), with_ci(r, "precision_strict"), with_ci(r, "precision_lenient_evidence_seen"),
                str(r["n_implausible"]), f"{r['reason_inactive']:.0%}" if r["reason_inactive"] is not None else "—"]) + " |")
        lines.append(f"\nKept − omitted, same images, {pct}% CI over images; `*` marks a CI that excludes zero. A difference "
                     f"with fewer than {MIN_SOUNDS_TO_INTERPRET} sounds in one of the groups is not interpreted.\n")
        lines.append("| model | plausible (lenient) | plausible (strict) | plausible (lenient), evidence seen |")
        lines.append("|---|---|---|---|")
        for m, _, _ in omission_pairs:
            lines.append("| " + " | ".join([m] + [diff_text(rule_diff.get(("kept_vs_omitted", m, name))) for name in RULE_METRICS]) + " |")

    lines.append("\n## Precision by type of rule\n")
    counts_text = ", ".join(f"{rules_per_type.get(kind, 0)} {kind.replace('_', ' ')}" for kind in RULE_TYPES)
    lines.append(f"Secondary analysis fixed before annotation. Each sound is classed by the rule of its node ({counts_text}). "
                 "Share of the sounds of each type judged plausible (lenient reading), with the number of sounds. "
                 "`pool_proposed` counts once each sound that some system or the pseudo-reference proposed for an image. "
                 f"A type with fewer than {MIN_SOUNDS_TO_INTERPRET} sounds (†) is not interpreted. `by_rule_type.csv` has the "
                 "strict reading and the sounds whose evidence was seen.\n")
    lines.append("| system | " + " | ".join(kind.replace("_", " ") for kind in RULE_TYPES) + " | single term − conjunction |")
    lines.append("|---|" + "---|" * (len(RULE_TYPES) + 1))
    type_cell = {(r["system"], r["rule_type"]): r for r in type_rows}
    for s in type_systems:
        cells = []
        for kind in RULE_TYPES:
            r = type_cell[(s, kind)]
            cells.append(f"{with_ci(r, 'precision_lenient')} (n = {r['n_sounds']})" + (" †" if r["too_few_to_interpret"] else ""))
        lines.append("| " + " | ".join([s] + cells + [diff_text(rule_diff.get(("single_term_vs_conjunction", s, "precision_lenient")))]) + " |")

    lines.append("\n## Most frequent sounds in the pool\n")
    lines.append("| sound | images | plausible (lenient) | plausible (strict) | mean rating (1 Sí – 4 No) | most common reason |")
    lines.append("|---|---|---|---|---|---|")
    for r in node_rows[:30]:
        lines.append("| " + " | ".join([
            r["name"], str(r["n_images_in_pool"]), f"{r['share_plausible_lenient']:.0%}", f"{r['share_plausible_strict']:.0%}",
            _fmt(r["mean_rating"], 2), REASON_LABELS.get(r["most_common_reason"], r["most_common_reason"] or "—")]) + " |")

    if group_rows:
        shown = [s for s in systems if s != "random_baseline"]
        lines.append("\n## Precision (lenient) by scene group\n")
        lines.append(f"Scene group of the sampling strata ({key.get('strata_scene_system') or 'not recorded'}). Groups "
                     "with few images give unstable figures; `by_scene_group.csv` has the counts behind each cell.\n")
        lines.append("| scene group | images | plausible sounds per image | " + " | ".join(shown) + " |")
        lines.append("|---|---|---|" + "---|" * len(shown))
        cell = {(r["scene_group"], r["system"]): r for r in group_rows}
        for group in sorted({r["scene_group"] for r in group_rows}):
            n_group = sum(1 for g in group_of if g == group)
            lines.append("| " + " | ".join(
                [group, str(n_group), _fmt(cell[(group, shown[0])]["plausible_sounds_in_pool_per_image"], 1)]
                + [_fmt(cell[(group, s)]["precision_lenient"], 2) for s in shown]) + " |")

    if scene_rows:
        lines.append("\n## Scene labels against the human judgement\n")
        lines.append("Share of images whose predicted scene label was judged right: strict counts only «Sí», lenient "
                     "also «En parte». Images where the source has no prediction are left out.\n")
        lines.append("| scene source | images | correct (strict) | correct (lenient) |")
        lines.append("|---|---|---|---|")
        for r in scene_rows:
            lines.append("| " + " | ".join([f"{r['scene_source']} ({r['target']})", str(r["n_images"]),
                                           with_ci(r, "accuracy_strict"), with_ci(r, "accuracy_lenient")]) + " |")
        missing_labels = sum(r["unjudged_labels"] for r in scene_rows)
        if missing_labels:
            lines.append(f"\n_{missing_labels} predicted labels had no judgement and were left out._")
    if scene_comparison_rows:
        lines.append(f"\nPaired differences (A − B) on the images both sources labelled; `*` marks a {pct}% CI that "
                     "excludes zero; p is a paired sign-flip test on the strict reading, Holm-adjusted.\n")
        lines.append("| A − B | images | strict | p (Holm) | lenient |")
        lines.append("|---|---|---|---|---|")
        for r in scene_comparison_rows:
            cells = []
            for name in ("accuracy_strict", "accuracy_lenient"):
                text = f"{r[name + '_diff']:+.3f}"
                if r[name + "_ci_low"] is not None:
                    text += f" [{r[name + '_ci_low']:+.3f}, {r[name + '_ci_high']:+.3f}]" + (" *" if r[name + "_ci_excludes_zero"] else "")
                cells.append(text)
            lines.append("| " + " | ".join([f"{r['source_a']} − {r['source_b']}", str(r["n_images"]), cells[0],
                                           _fmt(r["p_holm_strict"]), cells[1]]) + " |")
    if scene_metric_rows:
        lines.append(f"\n## Does the automatic scene metric follow the human judgement? (`{args.scene_metric}`)\n")
        lines.append("Mean of the automatic score on the images whose label was judged right and on those judged wrong "
                     "(strict reading), and the AUC: the probability that a right label scores above a wrong one. "
                     "An AUC of 0.5 means the automatic score does not tell them apart.\n")
        lines.append(f"| scene source | right | wrong | mean when right | mean when wrong | AUC | {pct}% CI | AUC (lenient) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in scene_metric_rows:
            ci_text = (f"[{_fmt(r['auc_strict_ci_low'])}, {_fmt(r['auc_strict_ci_high'])}]"
                       if r["auc_strict_ci_low"] is not None else "—")
            lines.append("| " + " | ".join([
                r["scene_source"], str(r["n_right_strict"]), str(r["n_wrong_strict"]), _fmt(r["mean_when_right_strict"]),
                _fmt(r["mean_when_wrong_strict"]), _fmt(r["auc_strict"]), ci_text, _fmt(r["auc_lenient"])]) + " |")

    if relation_rows:
        lines.append("\n## Automatic score (pseudo-reference) vs human score, same images\n")
        lines.append("| system | images | mean F1 vs pseudo-reference | mean F1 vs human (lenient) | Spearman per image |")
        lines.append("|---|---|---|---|---|")
        for r in relation_rows:
            lines.append("| " + " | ".join([r["system"], str(r["n_images"]), _fmt(r["mean_f1_vs_pseudo_reference"]),
                                           _fmt(r["mean_f1_vs_human_lenient"]), _fmt(r["spearman_per_image"])]) + " |")
        if len(relation_rows) >= 3:
            rho = spearman([r["mean_f1_vs_pseudo_reference"] for r in relation_rows],
                           [r["mean_f1_vs_human_lenient"] for r in relation_rows])
            lines.append(f"\nSpearman between the two system rankings ({len(relation_rows)} systems): {_fmt(rho)}.")

    if disagreement_rows:
        lines.append(disagreement_note)

    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"[OK] written to {out}")


if __name__ == "__main__":
    main()
