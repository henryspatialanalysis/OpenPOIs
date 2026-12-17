#!/usr/bin/env python
"""
Draw the change-detection precision sample (the release gate in
docs/change-detection.md) and the rows a survivor-rule change removed.

Inputs are two review CSVs from ``diff_change_detection.py``: the run being
released, and a counterfactual written under the previous rule (for the
2026-12-17 outline rule: ``apply_change_detection.py --centroid-survivors-only
--output-suffix=cd_centroid``). Writes into ``--out-dir``:

    shadow_sample_<version>.csv        --n random demotions of the release run
                                       (gate: >= 70% really closed or moved)
    survivor_rule_removed_<version>.csv demotions the counterfactual made that
                                       the release run no longer makes, all of
                                       them up to --max-removed (sampled above)

Usage:
    python scripts/conflation/sample_cd_vetting.py \\
        --release-csv .../demoted_cd.csv --counterfactual-csv .../demoted_centroid.csv \\
        --out-dir ~/data/openpois/conflation/<v>/cd_sample
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from config_versioned import Config


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--release-csv", required = True)
    parser.add_argument("--counterfactual-csv", default = None)
    parser.add_argument("--out-dir", required = True)
    parser.add_argument("--n", type = int, default = 120)
    parser.add_argument("--max-removed", type = int, default = 120)
    parser.add_argument("--seed", type = int, default = 20261217)
    args = parser.parse_args()

    version = Config("~/repos/openpois/config.yaml").get("versions", "conflation")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents = True, exist_ok = True)

    release = pd.read_csv(Path(args.release_csv).expanduser())
    print(f"Release demotions: {len(release):,}")
    sample = release.sample(
        n = min(args.n, len(release)), random_state = args.seed,
    ).reset_index(drop = True)
    sample.insert(0, "row", range(1, len(sample) + 1))
    path = out_dir / f"shadow_sample_{version}.csv"
    sample.to_csv(path, index = False)
    print(f"  sampled {len(sample)} -> {path}")
    if "shared_label" in sample.columns:
        print(sample["shared_label"].value_counts().head(10).to_string())

    if args.counterfactual_csv:
        cf = pd.read_csv(Path(args.counterfactual_csv).expanduser())
        removed = cf[~cf["unified_id"].isin(release["unified_id"])]
        added = release[~release["unified_id"].isin(cf["unified_id"])]
        print(
            f"Counterfactual demotions: {len(cf):,}; removed by the new rule: "
            f"{len(removed):,}; added by it: {len(added):,}"
        )
        if "shared_label" in removed.columns:
            print(removed["shared_label"].value_counts().head(10).to_string())
        if len(removed) > args.max_removed:
            removed = removed.sample(n = args.max_removed, random_state = args.seed)
        removed = removed.reset_index(drop = True)
        removed.insert(0, "row", range(1, len(removed) + 1))
        path = out_dir / f"survivor_rule_removed_{version}.csv"
        removed.to_csv(path, index = False)
        print(f"  wrote {len(removed)} -> {path}")


if __name__ == "__main__":
    main()
