"""Split the annotation page of the human plausibility study into balanced parts.

The images of the study are divided into parts of equal size that keep the
sampling strata (scene group x empty / non-empty pseudo-reference), so each
part is a stratified sample of the study and of the evaluation set. Two uses:

- sharing one more rating between annotators who cannot do the whole study:
  the main annotators rate every image and each extra annotator rates one
  part, so every image gets the same number of ratings;
- annotating the study in stages: it can stop after a part and still be
  described as a stratified sample.

The split is a random partition with a fixed seed: the images of each stratum
are shuffled and dealt in turn to the parts. It must be drawn before anyone
annotates the study.

A part page keeps the study id of the original page, so the CSV files it
exports are analysed with the same key and the same command as the whole
study. It carries a ``part`` label, which the page uses to name the exported
files (``<study_id>_part1_<annotator>.csv``) and to keep the progress of each
part separate.

Strata are read either from the private key (``--key``) or recomputed, as the
package builder does, from the per-image CSVs of the evaluation
(``--per-image`` and ``--scene-per-image``). Nothing else is read from the key.

Outputs, in ``--output-dir`` (default: the folder of ``--page``):

``annotate_main_part<k>.html``     one annotation page per part
``<study_id>_part<k>_ids.txt``     the image ids of each part
``<study_id>_parts_strata.csv``    images per stratum in the study and in each part

Example::

    python -m scripts.evaluation.split_plausibility_study \\
      --page outputs/plausibility_v2/annotate_main.html \\
      --key outputs/plausibility_v2/key_main.json \\
      --parts 2 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PLACEHOLDER = "__STUDY_JSON__"
STUDY_BLOCK = re.compile(r'<script id="study-data" type="application/json">(.*?)</script>', re.S)


def default_template_path() -> Path:
    return Path(__file__).resolve().parents[2] / "resources" / "plausibility_annotation_template.html"


def read_study(page: Path) -> dict:
    """The study embedded in an annotation page written by build_plausibility_pool.py."""
    match = STUDY_BLOCK.search(page.read_text(encoding="utf-8"))
    if not match:
        raise SystemExit(f"STOP: {page} has no embedded study; is it an annotation page?")
    return json.loads(match.group(1).replace("<\\/", "</"))


def strata_from_key(path: Path, image_ids: list[str]) -> dict[str, tuple[str, str]]:
    images = json.loads(path.read_text(encoding="utf-8"))["images"]
    out = {}
    for image_id in image_ids:
        strata = (images.get(image_id) or {}).get("strata")
        if not strata:
            raise SystemExit(f"STOP: {path} has no strata for image {image_id}")
        out[image_id] = (strata["scene_group"], "empty" if strata["empty_reference"] else "non-empty")
    return out


def strata_from_csvs(per_image: Path, scene_per_image: Path, reference_system: str, scene_system: str,
                     image_ids: list[str]) -> dict[str, tuple[str, str]]:
    """Same definition as build_plausibility_pool.py: scene group predicted by
    ``scene_system`` and whether the pseudo-reference of the image is empty."""
    wanted = set(image_ids)
    ref_target, scene_target = tuple(reference_system.split("/", 1)), tuple(scene_system.split("/", 1))
    empty: dict[str, bool] = {}
    with open(per_image, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["image_id"] in wanted and (row["detector"], row["scene_model"]) == ref_target:
                empty[row["image_id"]] = not [t for t in (row.get("gt_audioset_tags") or "").split("|") if t]
    group: dict[str, str] = {}
    with open(scene_per_image, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["image_id"] in wanted and (row["detector"], row["scene_model"]) == scene_target:
                group[row["image_id"]] = row.get("scene_group") or "unknown"
    missing = [i for i in image_ids if i not in empty or i not in group]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} study images have no row for {reference_system} / {scene_system} "
                         f"in the CSVs, e.g. {missing[:5]}")
    return {i: (group[i], "empty" if empty[i] else "non-empty") for i in image_ids}


def partition(strata: dict[str, tuple[str, str]], n_parts: int, seed: int) -> list[list[str]]:
    """Shuffle each stratum and deal its images in turn. Strata are visited
    with the empty-reference ones first, so both the empty / non-empty balance
    and the scene groups stay within one or two images of an even split."""
    rng = random.Random(seed)
    members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for image_id, key in strata.items():
        members[key].append(image_id)
    dealt: list[str] = []
    for key in sorted(members, key=lambda k: (k[1], k[0])):
        block = sorted(members[key])
        rng.shuffle(block)
        dealt.extend(block)
    return [sorted(dealt[k::n_parts]) for k in range(n_parts)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", required=True, help="Annotation page of the whole study (annotate_main.html).")
    parser.add_argument("--key", default=None, help="key_main.json; only the strata of each image are read.")
    parser.add_argument("--per-image", default=None, help="AudioSet per-image CSV (instead of --key).")
    parser.add_argument("--scene-per-image", default=None, help="Scene per-image CSV (instead of --key).")
    parser.add_argument("--reference-system", default="owlv2/densenet161")
    parser.add_argument("--strata-scene-system", default="owlv2/densenet161")
    parser.add_argument("--parts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--template", default=None)
    parser.add_argument("--output-dir", default=None, help="Default: the folder of --page.")
    args = parser.parse_args(argv)

    csv.field_size_limit(sys.maxsize)
    page = Path(args.page)
    study = read_study(page)
    image_ids = [image["image_id"] for image in study["images"]]
    if study.get("part"):
        raise SystemExit(f"STOP: {page} is already a part ({study['part']}) of a study.")
    if not 2 <= args.parts <= len(image_ids):
        raise SystemExit("STOP: --parts must be between 2 and the number of images.")
    if args.key:
        strata = strata_from_key(Path(args.key), image_ids)
    elif args.per_image and args.scene_per_image:
        strata = strata_from_csvs(Path(args.per_image), Path(args.scene_per_image), args.reference_system,
                                  args.strata_scene_system, image_ids)
    else:
        raise SystemExit("STOP: give --key, or --per-image together with --scene-per-image.")

    template = (Path(args.template) if args.template else default_template_path()).read_text(encoding="utf-8")
    if PLACEHOLDER not in template or "STUDY.part" not in template:
        raise SystemExit("STOP: the page template does not support parts (no STUDY.part); update the repository.")

    parts = partition(strata, args.parts, args.seed)
    by_id = {image["image_id"]: image for image in study["images"]}
    out = Path(args.output_dir) if args.output_dir else page.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = page.stem                                                      # annotate_main
    base_title = study.get("title") or "Estudio de plausibilidad sonora"

    print(f"{study['study_id']}: {len(image_ids)} images split into {args.parts} parts (seed {args.seed}).")
    print(f"{'part':<8}{'images':>8}{'empty ref.':>12}{'sounds':>9}{'objects':>9}{'places':>8}{'items':>8}")
    for k, ids in enumerate(parts, start=1):
        label = f"part{k}"
        part_study = {**study, "part": label, "title": f"{base_title} (parte {k} de {args.parts})",
                      "images": [by_id[i] for i in ids]}
        public = json.dumps(part_study, ensure_ascii=False)
        (out / f"{stem}_{label}.html").write_text(template.replace(PLACEHOLDER, public.replace("</", "<\\/")), encoding="utf-8")
        (out / f"{study['study_id']}_{label}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        n_sounds = sum(len(by_id[i]["sounds"]) for i in ids)
        n_objects = sum(len(by_id[i]["objects"]) for i in ids)
        n_scenes = sum(len(by_id[i].get("scenes", [])) for i in ids)
        n_empty = sum(1 for i in ids if strata[i][1] == "empty")
        print(f"{label:<8}{len(ids):>8}{n_empty:>12}{n_sounds:>9}{n_objects:>9}{n_scenes:>8}{n_sounds + n_objects + n_scenes:>8}")

    counts = [Counter(strata[i] for i in ids) for ids in parts]
    total = Counter(strata.values())
    with open(out / f"{study['study_id']}_parts_strata.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_group", "pseudo_reference", "study"] + [f"part{k}" for k in range(1, args.parts + 1)])
        for key in sorted(total):
            writer.writerow([key[0], key[1], total[key]] + [c[key] for c in counts])
    print(f"\n{'scene group':<26}{'study':>7}" + "".join(f"{'part' + str(k):>7}" for k in range(1, args.parts + 1)))
    for group in sorted({key[0] for key in total}):
        row = [sum(v for key, v in c.items() if key[0] == group) for c in [total] + counts]
        print(f"{group:<26}" + "".join(f"{v:>7}" for v in row))
    print(f"\nPages: {out / (stem + '_part<k>.html')}. They go next to the images/ folder, like the page of the whole study.")
    print("Exported files are named <study_id>_part<k>_<annotator>.csv and are analysed with the key of the whole study.")


if __name__ == "__main__":
    main()
