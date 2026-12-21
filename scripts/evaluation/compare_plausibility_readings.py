"""Put several readings of the human plausibility study side by side.

When the annotators do not agree well enough to give one consensus, the same
analysis is run under several readings of the annotations (each annotator
alone, both must agree, one is enough). This script computes nothing from the
annotations: it reads the folders written by ``analyze_plausibility.py``, one
per reading, and for every contrast that analysis reports it shows the
difference and its CI in each reading and says whether the contrast keeps its
direction in all of them.

Contrasts: the paired comparisons between systems (``comparisons.csv``), those
between scene sources (``scene_comparisons.csv``) and those of the two
secondary analyses (``rule_differences.csv``).

Verdict of a contrast, fixed in ``docs/plausibility_study.md`` before any
system-level table was seen:

- ``robust``: same sign in every reading and every CI excludes zero;
- ``same_direction``: same sign in every reading, but some CI includes zero;
- ``depends_on_reading``: the sign changes between readings, or the
  difference is zero in one;
- ``not_interpreted``: the contrast is missing in some reading, or one of its
  groups has too few sounds in some reading.

It also reports, per system and reading, the main figures, and Kendall's
tau-b between the order in which two readings put the systems of the pool.

Example::

    python -m scripts.evaluation.compare_plausibility_readings \\
      --reading A1=outputs/plausibility_v2/readings/A1 \\
      --reading A2=outputs/plausibility_v2/readings/A2 \\
      --reading both=outputs/plausibility_v2/readings/both \\
      --reading either=outputs/plausibility_v2/readings/either \\
      --rank-between A1 A2 \\
      --output-dir outputs/plausibility_v2/readings/comparison
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

from scripts.evaluation.bootstrap_stats import _fmt, write_csv


NOT_SYSTEMS = ("pseudo_reference", "random_baseline")
SYSTEM_FIGURES = ("precision_lenient", "precision_strict", "recall_pool_lenient", "evidence_fidelity", "f1_human_lenient")
RANK_FIGURES = ("precision_lenient", "recall_pool_lenient", "evidence_fidelity", "f1_human_lenient")
VERDICTS = ("robust", "same_direction", "depends_on_reading", "not_interpreted")


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(text: str | None) -> float | None:
    return float(text) if text not in (None, "") else None


def contrasts_of(folder: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Every contrast a reading reports, keyed by (analysis, subject, contrast, metric)."""
    found: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in read_rows(folder / "comparisons.csv"):
        key = ("systems", "", f"{row['system_a']} - {row['system_b']}", row["metric"])
        found[key] = {"diff": number(row["diff"]), "ci_low": number(row["ci_low"]), "ci_high": number(row["ci_high"]),
                      "too_few": False}
    for row in read_rows(folder / "scene_comparisons.csv"):
        for metric in ("accuracy_strict", "accuracy_lenient"):
            key = ("scene_sources", "", f"{row['source_a']} - {row['source_b']}", metric)
            found[key] = {"diff": number(row[metric + "_diff"]), "ci_low": number(row[metric + "_ci_low"]),
                          "ci_high": number(row[metric + "_ci_high"]), "too_few": False}
    for row in read_rows(folder / "rule_differences.csv"):
        key = (row["analysis"], row["system"], f"{row['group_a']} - {row['group_b']}", row["metric"])
        found[key] = {"diff": number(row["diff"]), "ci_low": number(row["ci_low"]), "ci_high": number(row["ci_high"]),
                      "too_few": row["too_few_to_interpret"] == "True"}
    return found


def verdict(cells: list[dict[str, Any] | None]) -> str:
    if any(c is None or c["diff"] is None or c["ci_low"] is None or c["too_few"] for c in cells):
        return "not_interpreted"
    signs = {(c["diff"] > 0) - (c["diff"] < 0) for c in cells}
    if len(signs) != 1 or 0 in signs:
        return "depends_on_reading"
    if all(c["ci_low"] > 0 or c["ci_high"] < 0 for c in cells):
        return "robust"
    return "same_direction"


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Kendall's tau-b: rank agreement between two orderings, with ties."""
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reading", action="append", required=True, metavar="NAME=DIR",
                        help="A reading and the folder analyze_plausibility.py wrote for it. Repeatable; at least two.")
    parser.add_argument("--rank-between", nargs=2, default=None, metavar=("NAME", "NAME"),
                        help="Two readings whose ordering of the systems is compared (Kendall's tau-b). "
                             "Default: the first two.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    csv.field_size_limit(sys.maxsize)

    readings: dict[str, Path] = {}
    for item in args.reading:
        name, _, folder = item.partition("=")
        if not name or not folder or name in readings:
            raise SystemExit(f"--reading {item}: expected NAME=DIR with a name of its own")
        if not (Path(folder) / "systems.csv").is_file():
            raise SystemExit(f"--reading {item}: no systems.csv there; run the full analysis for this reading first")
        readings[name] = Path(folder)
    if len(readings) < 2:
        raise SystemExit("At least two readings are needed.")
    names = list(readings)
    rank_pair = tuple(args.rank_between) if args.rank_between else (names[0], names[1])
    if any(r not in readings for r in rank_pair):
        raise SystemExit(f"--rank-between {rank_pair}: not among the readings {names}")

    # ---- contrasts ------------------------------------------------------------
    per_reading = {name: contrasts_of(folder) for name, folder in readings.items()}
    keys: list[tuple[str, str, str, str]] = []
    for name in names:                                        # the order of the first reading that has each one
        keys += [k for k in per_reading[name] if k not in keys]
    contrast_rows = []
    for key in keys:
        cells = [per_reading[name].get(key) for name in names]
        row: dict[str, Any] = {"analysis": key[0], "subject": key[1], "contrast": key[2], "metric": key[3],
                               "verdict": verdict(cells)}
        for name, cell in zip(names, cells):
            row[f"diff_{name}"] = cell["diff"] if cell else None
            row[f"ci_low_{name}"] = cell["ci_low"] if cell else None
            row[f"ci_high_{name}"] = cell["ci_high"] if cell else None
        contrast_rows.append(row)

    # ---- systems --------------------------------------------------------------
    systems_of = {name: {r["system"]: r for r in read_rows(folder / "systems.csv")} for name, folder in readings.items()}
    system_names = [s for s in systems_of[names[0]] if all(s in systems_of[n] for n in names)]
    system_rows = []
    for s in system_names:
        for name in names:
            source = systems_of[name][s]
            system_rows.append({"system": s, "reading": name, "n_images": source["n_images"],
                                "n_predicted_sounds": source["n_predicted_sounds"],
                                **{f: number(source.get(f)) for f in SYSTEM_FIGURES},
                                **{f + "_ci_low": number(source.get(f + "_ci_low")) for f in SYSTEM_FIGURES},
                                **{f + "_ci_high": number(source.get(f + "_ci_high")) for f in SYSTEM_FIGURES}})
    pool_systems = [s for s in system_names if s not in NOT_SYSTEMS]
    rank_rows = []
    for figure in RANK_FIGURES:
        pairs = [(number(systems_of[rank_pair[0]][s].get(figure)), number(systems_of[rank_pair[1]][s].get(figure)))
                 for s in pool_systems]
        pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
        rank_rows.append({"reading_a": rank_pair[0], "reading_b": rank_pair[1], "figure": figure, "n_systems": len(pairs),
                          "kendall_tau_b": kendall_tau_b([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 1 else None})

    # ---- rankers (score_ranking.csv, when the readings were run with --scores) --
    score_rows = []
    for name, folder in readings.items():
        for source in read_rows(folder / "score_ranking.csv"):
            score_rows.append({"scorer": source["scorer"], "pool": source["pool"], "reading": name,
                               **{f: number(source.get(f)) for f in
                                  ("n_images_auc_lenient", "auc_lenient", "auc_lenient_ci_low", "auc_lenient_ci_high",
                                   "n_images_auc_strict", "auc_strict", "auc_strict_ci_low", "auc_strict_ci_high")}})

    # ---- write ----------------------------------------------------------------
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(contrast_rows, out / "readings_contrasts.csv")
    write_csv(system_rows, out / "readings_systems.csv")
    write_csv(rank_rows, out / "readings_rank_agreement.csv")
    if score_rows:
        write_csv(score_rows, out / "readings_scores.csv")

    def cell_text(row: dict[str, Any], name: str) -> str:
        diff = row[f"diff_{name}"]
        if diff is None:
            return "—"
        if row[f"ci_low_{name}"] is None:
            return f"{diff:+.3f}"
        star = " *" if row[f"ci_low_{name}"] > 0 or row[f"ci_high_{name}"] < 0 else ""
        return f"{diff:+.3f} [{row[f'ci_low_{name}']:+.3f}, {row[f'ci_high_{name}']:+.3f}]{star}"

    lines = ["# Readings of the human plausibility study, side by side\n",
             "Readings: " + "; ".join(f"`{name}` ({folder})" for name, folder in readings.items()) + ".\n",
             "A contrast is **robust** when it has the same sign in every reading and every CI excludes zero; "
             "**same direction** when the sign is the same but some CI includes zero; **depends on the reading** when "
             "the sign changes; **not interpreted** when it is missing in a reading or a group has too few sounds. "
             "`*` marks a CI that excludes zero.\n"]
    counts = {v: sum(1 for r in contrast_rows if r["verdict"] == v) for v in VERDICTS}
    lines.append("Contrasts: " + ", ".join(f"{counts[v]} {v.replace('_', ' ')}" for v in VERDICTS) + ".\n")
    for analysis in dict.fromkeys(r["analysis"] for r in contrast_rows):
        lines.append(f"\n## {analysis.replace('_', ' ')}\n")
        lines.append("| contrast | metric | " + " | ".join(names) + " | verdict |")
        lines.append("|---|---|" + "---|" * len(names) + "---|")
        for r in contrast_rows:
            if r["analysis"] != analysis:
                continue
            label = (r["subject"] + ": " if r["subject"] else "") + r["contrast"]
            lines.append("| " + " | ".join([label, r["metric"]] + [cell_text(r, n) for n in names]
                                           + [r["verdict"].replace("_", " ")]) + " |")
    lines.append("\n## Systems under each reading\n")
    for figure in SYSTEM_FIGURES:
        lines.append(f"\n**{figure}**\n")
        lines.append("| system | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        cell = {(r["system"], r["reading"]): r for r in system_rows}
        for s in system_names:
            lines.append("| " + " | ".join([s] + [_fmt(cell[(s, n)][figure]) for n in names]) + " |")
    lines.append(f"\n## Do `{rank_pair[0]}` and `{rank_pair[1]}` put the systems in the same order?\n")
    lines.append(f"Kendall's tau-b over the {len(pool_systems)} systems of the pool: 1 is the same order, 0 no relation, "
                 "−1 the opposite order.\n")
    lines.append("| figure | systems | tau-b |")
    lines.append("|---|---|---|")
    for r in rank_rows:
        lines.append(f"| {r['figure']} | {r['n_systems']} | {_fmt(r['kendall_tau_b'])} |")
    if score_rows:
        lines.append("\n## Rankers under each reading\n")
        lines.append("AUC, per image, of a system's score between the sounds of the pool judged plausible and those judged "
                     "not plausible (lenient reading); 0.5 is chance. It is above chance under a reading when its CI "
                     "excludes 0.5.\n")
        lines.append("| scorer | pool | " + " | ".join(names) + " |")
        lines.append("|---|---|" + "---|" * len(names))
        score_cell = {(r["scorer"], r["pool"], r["reading"]): r for r in score_rows}
        for scorer, pool in dict.fromkeys((r["scorer"], r["pool"]) for r in score_rows):
            cells = []
            for name in names:
                r = score_cell.get((scorer, pool, name))
                if r is None or r["auc_lenient"] is None:
                    cells.append("—")
                elif r["auc_lenient_ci_low"] is None:
                    cells.append(_fmt(r["auc_lenient"]))
                else:
                    cells.append(f"{_fmt(r['auc_lenient'])} [{_fmt(r['auc_lenient_ci_low'])}, {_fmt(r['auc_lenient_ci_high'])}]")
            lines.append("| " + " | ".join([scorer, pool] + cells) + " |")
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"[OK] written to {out}")


if __name__ == "__main__":
    main()
