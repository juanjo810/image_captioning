"""Add the candidates of systems outside the pool to a plausibility study that is already built.

The pool of the human study is closed when the pages are handed out. A system
evaluated later (an external baseline) proposes sounds that nobody will judge.
While some annotators have not started, their pages can still be extended: this
script adds, image by image, the sounds that the extra systems propose and the
pool does not have, and the visual terms those systems cite as evidence.

What it guarantees:

- Every item of the original page stays, unchanged: same images, same sounds
  (the random ones included), same visual terms, same scene labels. An extended
  page is the original page plus items, so the answers of an annotator who uses
  the original page and those of one who uses the extended page refer to the
  same items and are analysed together.
- Nothing is drawn at random and nothing is removed: the same inputs give the
  same pages.
- The study id does not change. The extended pages carry a ``part`` label, which
  only names the exported files (``<study_id>_plus_<annotator>.csv``) and keeps
  their progress apart from that of the original pages.

The key is extended too (``key_main_plus.json``): it records the extra systems,
what each one predicts and, for every image, which sounds and terms were added.
The analysis needs that list: the sounds added here do not belong to the pool
of the original systems, so they must not enter their coverage or their F1.

Outputs, in ``--output-dir`` (default: the folder of ``--page``):

``annotate_main_plus.html``           the whole study, extended
``annotate_main_plus_part<k>.html``   one page per ``--part-ids`` file
``study_main_plus.json``              the items of the extended study (no system names)
``key_main_plus.json``                **private**, like the original key

Example::

    python -m scripts.evaluation.extend_plausibility_pool \\
      --page outputs/plausibility_v2/annotate_main.html \\
      --key outputs/plausibility_v2/key_main.json \\
      --manifest outputs/manifests/3000/predictions_manifest_direct.csv \\
      --manifest outputs/manifests/3000/predictions_manifest_clip.csv \\
      --system gemma_direct=unknown/workflow_a_gemma4 \\
      --system qwen_direct=unknown/workflow_a_qwen \\
      --system clip=unknown/clip_zeroshot_vith14_nonempty \\
      --system clip_conservative=unknown/clip_zeroshot_vith14 \\
      --part-ids resources/plausibility_v2/plausibility_v2_main_part1_ids.txt \\
      --part-ids resources/plausibility_v2/plausibility_v2_main_part2_ids.txt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

from scripts.evaluation.split_plausibility_study import PLACEHOLDER, default_template_path, read_study

RESERVED = {"pseudo_reference", "random_baseline"}


def default_ontology_path() -> Path:
    return Path(__file__).resolve().parents[2] / "ontology.json"


def parse_systems(values: list[str]) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for value in values:
        if "=" not in value or "/" not in value.split("=", 1)[1]:
            raise SystemExit(f"STOP: --system expects NAME=detector/scene_model, got {value!r}")
        name, target = value.split("=", 1)
        if name in out:
            raise SystemExit(f"STOP: --system {name} is given twice.")
        out[name] = tuple(target.split("/", 1))  # type: ignore[assignment]
    return out


def read_predictions(manifests: list[str], systems: dict[str, tuple[str, str]], wanted: set[str]) -> dict[str, dict[str, dict[str, list[str]]]]:
    """system -> image -> node id -> cited visual terms, for the study images."""
    by_target = {target: name for name, target in systems.items()}
    predictions: dict[str, dict[str, dict[str, list[str]]]] = {name: {} for name in systems}
    for manifest in manifests:
        with open(manifest, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = by_target.get((row["detector"], row["scene_model"]))
                if name is None or row["image_id"] not in wanted:
                    continue
                core = json.loads(Path(row["json_path"]).read_text(encoding="utf-8")).get("core", {})
                nodes: dict[str, list[str]] = {}
                for node in core.get("nodes") or []:
                    node_id = node.get("audioset_id")
                    if node_id:
                        nodes[node_id] = sorted(set(nodes.get(node_id, [])) | set(node.get("visual_evidence_terms") or []))
                predictions[name][row["image_id"]] = nodes
    return predictions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", required=True, help="Annotation page of the whole study, as it was handed out.")
    parser.add_argument("--key", required=True, help="Its key (key_main.json).")
    parser.add_argument("--manifest", action="append", required=True, help="Prediction manifest CSV of the extra systems. Repeatable.")
    parser.add_argument("--system", action="append", required=True, help="NAME=detector/scene_model of an extra system. Repeatable.")
    parser.add_argument("--part-ids", action="append", default=[],
                        help="Text file with the image ids of one part of the study. Repeatable, in order: one extended "
                             "page is written per file. Together they must cover the study once.")
    parser.add_argument("--no-evidence-terms", action="store_true",
                        help="Do not add the visual terms the extra systems cite as evidence.")
    parser.add_argument("--suffix", default="plus", help="Label of the extended pages and files.")
    parser.add_argument("--template", default=None)
    parser.add_argument("--ontology", default=None)
    parser.add_argument("--output-dir", default=None, help="Default: the folder of --page.")
    args = parser.parse_args(argv)
    csv.field_size_limit(sys.maxsize)

    page, key_path = Path(args.page), Path(args.key)
    study = read_study(page)
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if study.get("part"):
        raise SystemExit(f"STOP: {page} is a part ({study['part']}); extend the page of the whole study.")
    if key.get("study_id") != study["study_id"]:
        raise SystemExit(f"STOP: {key_path} is the key of {key.get('study_id')!r}, the page is {study['study_id']!r}.")
    if key.get("extra_systems"):
        raise SystemExit(f"STOP: {key_path} is already an extended key; start from the original one.")
    image_ids = [image["image_id"] for image in study["images"]]
    missing = [i for i in image_ids if i not in key["images"]]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} images of the page are not in the key, e.g. {missing[:5]}")

    systems = parse_systems(args.system)
    clash = sorted((set(systems) & set(key["systems"])) | (set(systems) & RESERVED))
    if clash:
        raise SystemExit(f"STOP: these names are already systems of the study: {clash}")
    same_target = sorted(name for name, target in systems.items() if "/".join(target) in set(key["systems"].values()))
    if same_target:
        raise SystemExit(f"STOP: these extra systems are already in the pool under another name: {same_target}")
    predictions = read_predictions(args.manifest, systems, set(image_ids))
    empty = [name for name in systems if not predictions[name]]
    if empty:
        raise SystemExit(f"STOP: no prediction on the study images for {empty}; check --manifest and --system.")

    ontology = {node["id"]: node for node in json.loads(
        (Path(args.ontology) if args.ontology else default_ontology_path()).read_text(encoding="utf-8"))}
    template = (Path(args.template) if args.template else default_template_path()).read_text(encoding="utf-8")
    if PLACEHOLDER not in template or "STUDY.part" not in template:
        raise SystemExit("STOP: the page template does not support labelled pages (no STUDY.part); update the repository.")

    # ---- extend every image ----------------------------------------------------
    new_key = copy.deepcopy(key)
    new_key["extra_systems"] = {name: "/".join(target) for name, target in systems.items()}
    new_images: list[dict[str, Any]] = []
    stats = {name: {"images": 0, "nodes": 0, "in_pool": 0} for name in systems}
    n_added_sounds = n_added_objects = 0
    for image in study["images"]:
        image_id = image["image_id"]
        original_sounds = [s["id"] for s in image["sounds"]]
        original_objects = list(image["objects"])
        proposed: set[str] = set()
        cited: set[str] = set()
        key_extra: dict[str, Any] = {}
        for name in systems:
            nodes = predictions[name].get(image_id)
            key_extra[name] = {"has_prediction": nodes is not None, "nodes": nodes or {}}
            if nodes is None:
                continue
            stats[name]["images"] += 1
            stats[name]["nodes"] += len(nodes)
            stats[name]["in_pool"] += len(set(nodes) & set(original_sounds))
            proposed |= set(nodes)
            for evidence in nodes.values():
                cited |= set(evidence)
        unknown = sorted(n for n in proposed if n not in ontology)
        if unknown:
            raise SystemExit(f"STOP: image {image_id}: nodes missing from the ontology: {unknown[:5]}")
        extra_sounds = sorted(proposed - set(original_sounds))
        extra_objects = [] if args.no_evidence_terms else sorted(cited - set(original_objects))
        sounds = image["sounds"] + [{"id": s, "name": ontology[s]["name"], "description": ontology[s].get("description", "")}
                                    for s in extra_sounds]
        new_image = {**image, "sounds": sorted(sounds, key=lambda s: s["name"]),
                     "objects": sorted(set(original_objects) | set(extra_objects))}
        # The original page must be contained in the extended one, item by item.
        assert [s for s in new_image["sounds"] if s["id"] in set(original_sounds)] == sorted(image["sounds"], key=lambda s: s["name"])
        assert set(original_objects) <= set(new_image["objects"]) and new_image.get("scenes") == image.get("scenes")
        assert len({s["id"] for s in new_image["sounds"]}) == len(new_image["sounds"])
        new_images.append(new_image)
        new_key["images"][image_id]["extra_systems"] = key_extra
        new_key["images"][image_id]["extra_sounds"] = extra_sounds
        new_key["images"][image_id]["extra_objects"] = extra_objects
        n_added_sounds += len(extra_sounds)
        n_added_objects += len(extra_objects)

    # ---- parts -------------------------------------------------------------------
    parts: list[list[str]] = []
    for path in args.part_ids:
        ids = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        parts.append(ids)
    if parts:
        flat = [i for ids in parts for i in ids]
        if len(flat) != len(set(flat)) or set(flat) != set(image_ids):
            raise SystemExit("STOP: the --part-ids files must cover the images of the study exactly once "
                             f"({len(set(flat))} distinct ids in {len(flat)} lines; the study has {len(image_ids)}).")

    out = Path(args.output_dir) if args.output_dir else page.parent
    out.mkdir(parents=True, exist_ok=True)
    stem, suffix = page.stem, args.suffix
    base_title = study.get("title") or "Estudio de plausibilidad sonora"
    by_id = {image["image_id"]: image for image in new_images}

    def write_page(name: str, label: str, title: str, ids: list[str]) -> tuple[int, int, int]:
        part_study = {**study, "part": label, "title": title, "images": [by_id[i] for i in ids]}
        public = json.dumps(part_study, ensure_ascii=False)
        (out / name).write_text(template.replace(PLACEHOLDER, public.replace("</", "<\\/")), encoding="utf-8")
        return (sum(len(by_id[i]["sounds"]) for i in ids), sum(len(by_id[i]["objects"]) for i in ids),
                sum(len(by_id[i].get("scenes", [])) for i in ids))

    pages = [(f"{stem}_{suffix}.html", suffix, base_title, image_ids)]
    for k, ids in enumerate(parts, start=1):
        ordered = [i for i in image_ids if i in set(ids)]
        pages.append((f"{stem}_{suffix}_part{k}.html", f"{suffix}_part{k}", f"{base_title} (parte {k} de {len(parts)})", ordered))
    key_name = key_path.stem + f"_{suffix}.json"
    study_name = key_name.replace("key_", "study_", 1) if key_name.startswith("key_") else f"study_{suffix}.json"
    extended_study = {**study, "part": suffix, "images": new_images}
    (out / study_name).write_text(json.dumps(extended_study, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / key_name).write_text(json.dumps(new_key, ensure_ascii=False, indent=1), encoding="utf-8")

    n_sounds = sum(len(i["sounds"]) for i in study["images"])
    n_objects = sum(len(i["objects"]) for i in study["images"])
    print(f"{study['study_id']}: {len(image_ids)} images. Sounds {n_sounds} -> {n_sounds + n_added_sounds} "
          f"(+{n_added_sounds}); visual terms {n_objects} -> {n_objects + n_added_objects} (+{n_added_objects}).")
    print(f"\n{'extra system':<22}{'images':>8}{'nodes':>8}{'in pool':>9}{'new':>7}")
    for name in systems:
        s = stats[name]
        print(f"{name:<22}{s['images']:>8}{s['nodes']:>8}{s['in_pool']:>9}{s['nodes'] - s['in_pool']:>7}")
    print("(a sound proposed by several extra systems is added once)")
    print(f"\n{'page':<36}{'label':>12}{'images':>8}{'sounds':>8}{'terms':>7}{'places':>8}{'items':>8}")
    for name, label, title, ids in pages:
        s, o, c = write_page(name, label, title, ids)
        print(f"{name:<36}{label:>12}{len(ids):>8}{s:>8}{o:>7}{c:>8}{s + o + c:>8}")
    print(f"\nPages and {study_name} in {out}. They go next to the images/ folder of the original study.")
    print(f"PRIVATE, coordination only: {out / key_name}. Analyse every annotation of this study with this key,")
    print("also those made with the original page.")


if __name__ == "__main__":
    main()
