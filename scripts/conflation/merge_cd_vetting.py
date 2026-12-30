#!/usr/bin/env python
"""
Check and merge the agents' verdicts on the change-detection sample (issue #53).

The prompt is in the ``verify-pipeline-run`` skill, "Change-detection sample". Each
agent gets some rows of ``shadow_sample_<version>.csv`` and writes a JSON list. This
script refuses the merge when a result could sit on the wrong place, or was given
without a search:

- an ``overture_id`` that was not sent, sent twice, or not answered
- a name that is not the name of that id
- a verdict outside the list, or fewer than one search

Prints the share that is really closed, replaced or moved, against the release gate
in docs/change-detection.md.

Usage:
    python scripts/conflation/merge_cd_vetting.py --sample <sample.csv> \
        --results <result_*.json ...> --out <merged.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

GONE = ("CLOSED", "REPLACED", "MOVED")
VERDICTS = GONE + ("OPEN_HERE", "UNCLEAR")
GATE = 0.70


def check_results(sample: pd.DataFrame, results: list[dict]) -> list[str]:
    """Problems that forbid the merge, as readable lines."""
    names = dict(zip(sample["overture_id"], sample["name"]))
    problems, seen = [], set()
    for item in results:
        key = item.get("overture_id")
        where = f"{key} ({item.get('name')})"
        if key not in names:
            problems.append(f"{where}: this id was not sent")
            continue
        if key in seen:
            problems.append(f"{where}: answered twice")
        seen.add(key)
        if str(item.get("name")).strip() != str(names[key]).strip():
            problems.append(f"{where}: the sample calls this id {names[key]!r}")
        if item.get("verdict") not in VERDICTS:
            problems.append(f"{where}: unknown verdict {item.get('verdict')!r}")
        searches = item.get("n_searches")
        if not isinstance(searches, int) or searches < 1:
            problems.append(f"{where}: no search reported (n_searches = {searches!r})")
    problems += [
        f"{key} ({names[key]}): no answer" for key in names if key not in seen
    ]
    return problems


def summarise(merged: pd.DataFrame) -> str:
    """The gate line and the share per event type."""
    gone = merged["verdict"].isin(GONE)
    lines = [
        f"{int(gone.sum())} of {len(merged)} really gone ({gone.mean():.1%}); "
        f"gate {GATE:.0%}: {'PASS' if gone.mean() >= GATE else 'FAIL'}",
        merged["verdict"].value_counts().to_string(),
    ]
    if "shadow_event_type" in merged.columns:
        by_event = gone.groupby(merged["shadow_event_type"]).agg(["sum", "size"])
        lines.append(by_event.rename(columns = {"sum": "gone", "size": "n"}).to_string())
    return "\n\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split("\n\n")[0])
    parser.add_argument("--sample", required = True, type = Path)
    parser.add_argument("--results", required = True, type = Path, nargs = "+")
    parser.add_argument("--out", required = True, type = Path)
    args = parser.parse_args()
    sample = pd.read_csv(args.sample)
    results = [
        {**item, "result_file": path.name}
        for path in args.results for item in json.loads(path.read_text())
    ]
    problems = check_results(sample, results)
    if problems:
        raise SystemExit(
            f"Not merged, {len(problems)} problem(s). Send these places again:\n  "
            + "\n  ".join(problems)
        )
    args.out.write_text(json.dumps(results, indent = 1, ensure_ascii = False))
    extra = [c for c in ("overture_id", "shadow_event_type", "shared_label")
             if c in sample.columns]
    print(summarise(pd.DataFrame(results).merge(sample[extra], on = "overture_id")))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
