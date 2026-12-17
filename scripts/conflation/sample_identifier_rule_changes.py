#!/usr/bin/env python
"""
Sample the matched pairs whose identifier evidence the 2026-12-17 rule changed,
for the precision-by-band review (.claude/docs/match-scoring.md).

The rule stops treating two different pages of one website
(``conflation.same_domain_websites_comparable: false``) and a phone held by many
POIs (``conflation.identifier_max_phone_holders``) as identifier disagreement.
For every matched pair in the baseline output this recomputes the identifier
status under the old exact-string rule and the new one, and keeps the pairs that
went from "comparable, disagreeing" to "not comparable": those are scored with
the no-identifier weights now, and include every pair the rule rescued from
below ``min_match_score``. Pairs the rule *lost* (a shared corporate phone was
their only agreement) are no longer matched and so are not in this file; compare
match counts with the prior release for those.

Writes, next to the conflated parquet:
    identifier_rule_sample.csv   --per-band pairs per score band, for vetting
    identifier_rule_changes.json counts by band and reason, top brands, Aldi

Usage:
    python scripts/conflation/sample_identifier_rule_changes.py [--per-band 30]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from config_versioned import Config

from openpois.conflation.match import (
    mask_widely_shared,
    normalize_identifier_array,
    registrable_domain,
)

# With identifier weights a comparable-but-disagreeing pair scores exactly
# (1 - w_id) = 0.8333 of its no-identifier composite (the two weight sets share
# the 20:40:40 ratio), so a changed pair scoring below 0.70 / 0.8333 = 0.84 now
# was rescued by the rule, and one above was matched before too.
BAND_EDGES = [0.70, 0.80, 0.84, 1.01]
BAND_LABELS = ["0.70-0.80 rescued", "0.80-0.84 rescued", "0.84-1.00 already matched"]


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--suffix", default = "baseline")
    parser.add_argument(
        "--path", default = None,
        help = "Read this conflated parquet instead (outputs go next to it).",
    )
    parser.add_argument("--per-band", type = int, default = 30)
    parser.add_argument("--seed", type = int, default = 20261217)
    args = parser.parse_args()

    config = Config("~/repos/openpois/config.yaml")
    base = config.get_file_path("conflation", "conflated")
    path = (
        Path(args.path).expanduser() if args.path
        else base.with_name(f"{base.stem}_{args.suffix}{base.suffix}")
    )
    max_holders = config.get(
        "conflation", "identifier_max_phone_holders", fail_if_none = False,
    )
    out_dir = path.parent

    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'; LOAD spatial;")
    print(f"Reading matched pairs from {path} ...")
    df = con.execute(f"""
        SELECT unified_id, osm_type, osm_id, overture_id, shared_label,
               osm_name, overture_name, osm_brand, overture_brand, match_score,
               match_distance_m, osm_website, overture_websites[1] AS overture_website,
               osm_phone, overture_phones[1] AS overture_phone,
               osm_addr_housenumber, osm_addr_street, osm_addr_city,
               overture_addr_street, overture_addr_city, overture_addr_state,
               ST_Y(ST_Centroid(geometry)) AS lat,
               ST_X(ST_Centroid(geometry)) AS lon
        FROM read_parquet('{path}') WHERE source = 'matched'
    """).df().astype(object)
    print(f"  {len(df):,} matched pairs")

    # Phone holder counts over every row of each source, as conflate.py counts
    # them over each snapshot (the baseline is close to it after dedup).
    phone_counts = {}
    for side, col in (("osm", "osm_phone"), ("overture", "overture_phones[1]")):
        raw = con.execute(
            f"SELECT {col} FROM read_parquet('{path}') "
            f"WHERE {col} IS NOT NULL"
        ).df().iloc[:, 0].to_numpy(dtype = object)
        phone_counts[side] = normalize_identifier_array(raw, "phone")

    def _shared_set(arr):
        if max_holders is None:
            return set()
        masked = mask_widely_shared(arr, int(max_holders))
        return set(arr[(arr != "") & (masked == "")])

    shared_osm = _shared_set(phone_counts["osm"])
    shared_ov = _shared_set(phone_counts["overture"])
    print(
        f"  phones held by > {max_holders} POIs: OSM {len(shared_osm):,}, "
        f"Overture {len(shared_ov):,}"
    )

    ow = normalize_identifier_array(df["osm_website"].to_numpy(), "website")
    vw = normalize_identifier_array(df["overture_website"].to_numpy(), "website")
    op = normalize_identifier_array(df["osm_phone"].to_numpy(), "phone")
    vp = normalize_identifier_array(df["overture_phone"].to_numpy(), "phone")

    web_both = (ow != "") & (vw != "")
    web_agree = web_both & (ow == vw)
    ph_both = (op != "") & (vp != "")
    ph_agree = ph_both & (op == vp)
    old_comparable = web_both | ph_both
    old_agree = web_agree | ph_agree

    same_site = np.zeros(len(df), dtype = bool)
    for i in np.flatnonzero(web_both & ~web_agree):
        same_site[i] = registrable_domain(ow[i]) == registrable_domain(vw[i])
    new_web_both = web_both & ~same_site
    op_new = np.where(np.isin(op, list(shared_osm)), "", op)
    vp_new = np.where(np.isin(vp, list(shared_ov)), "", vp)
    new_ph_both = (op_new != "") & (vp_new != "")
    new_comparable = new_web_both | new_ph_both

    # Wikidata is unchanged by the rule; a pair comparable on it keeps
    # identifier weights either way, so it is not in the changed set.
    changed = old_comparable & ~old_agree & ~new_comparable
    reason = np.where(
        same_site & ~(ph_both & ~new_ph_both), "same_site_website",
        np.where(~same_site & (ph_both & ~new_ph_both), "shared_phone", "both"),
    )
    df["reason"] = reason
    ch = df[changed].copy()
    ch["band"] = pd.cut(
        ch["match_score"].astype(float), BAND_EDGES,
        right = False, labels = BAND_LABELS,
    )
    print(f"  pairs whose identifier status changed: {len(ch):,}")

    name_lower = df["overture_name"].fillna("").astype(str).str.lower()
    summary = {
        "conflated": str(path),
        "n_matched": int(len(df)),
        "n_changed": int(len(ch)),
        "changed_by_band": ch["band"].value_counts().sort_index().to_dict(),
        "changed_by_reason": ch["reason"].value_counts().to_dict(),
        "top_changed_brands": (
            ch["overture_name"].fillna("").value_counts().head(25).to_dict()
        ),
        "aldi_matched": int(name_lower.str.contains(r"\baldi\b").sum()),
        "max_phone_holders": max_holders,
    }
    summary["changed_by_band"] = {
        str(k): int(v) for k, v in summary["changed_by_band"].items()
    }

    rng = np.random.default_rng(args.seed)
    parts = []
    for band, grp in ch.groupby("band", observed = True):
        take = min(args.per_band, len(grp))
        parts.append(grp.iloc[rng.choice(len(grp), take, replace = False)])
    sample = pd.concat(parts).reset_index(drop = True)
    sample.insert(0, "row", np.arange(1, len(sample) + 1))
    sample_path = out_dir / "identifier_rule_sample.csv"
    sample.to_csv(sample_path, index = False)
    summary_path = out_dir / "identifier_rule_changes.json"
    summary_path.write_text(json.dumps(summary, indent = 2, default = str))
    print(json.dumps(summary, indent = 2, default = str))
    print(f"Wrote {sample_path} ({len(sample)} rows) and {summary_path}")


if __name__ == "__main__":
    main()
