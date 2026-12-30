# Checklist: the run with December data

Written 2026-12-29 with the work on the open issues. The steps of the run itself are in
[remote-monthly-run.md](remote-monthly-run.md). This page adds what is new, and says which
issue each result closes.

## Dates (checked 2026-12-29)

- **Overture `2026-12-16.0`:** S3 keeps only the two latest releases. If that holds, it
  disappears with the February release, on **2027-02-24**.
- **OSM:** the extracts of 16 and 17 December are gone from Geofabrik. Daily extracts last
  under two weeks. The ones of 1 January are kept for years, so use **`us-270101`**, and
  set the dated URLs in `download.osm.*_pbf_url`. The server may still have its December
  snapshot; look before downloading. **If you reuse it,** write
  `snapshots/osm/<version>/download_metadata.json` by hand with
  `{"osm_snapshot_date": "2026-12-16"}`: that snapshot is older than the file, and the
  README would show 2026-12-17.

## Before the run

1. `openpois-remote.sh push-overrides`. Without the CSV the run now stops at once (#51).
2. Copy `osm_turnover_model/20260727_by_shared_label/model_metadata.json` to the server
   (`seed` does it). Without it the README names the wrong model commit, with a warning (#54).
3. Set `versions.id_registry` to the release being replaced. Its folder must also hold
   `conflated.parquet`: the switch count (#62) and the building link (#63) read it.
4. Remove `type_affinity_split_floor` only after the comparison below (#52).

## Turning on the matching switches

All are off. A national conflation takes about two hours and starts from the beginning each
time (the deduplicated Overture file is deleted after a successful run), so do not run it
once per switch:

1. `scripts/conflation/compare_match_options.py --out-dir <dir>` on the new snapshots gives
   the changed pairs of switches 1, 3 and 4 separately, for five areas, in a few minutes.
   Judge the samples there.
2. Run the national conflation once with everything off, for the comparison with last month.
3. Run it once more with the switches that passed. Number 2 changes the deduplication and
   can only be judged here. For another margin, run that step again.

After a **failed** run, the deduplicated file and the match checkpoints stay for a resume.
The script refuses them if the settings changed since; delete what it names.

| # | Setting in `conflation` | Expect | Check |
|---|---|---|---|
| 1 | `match_options.outline_labels` = the `big_box.labels` list (#57) | More big stores matched | "Big stores listed twice" near zero; 30 added pairs |
| 2 | `overture_internal_dedup.keep_published_record.enabled` (#62) | Far fewer switched records | Count with the switch off against on; try margins 0.02, 0.05, 0.10 |
| 3 | `match_options.redistribute_missing_name` (#68) | Same pairs, higher scores for unnamed ones | Added and removed near zero; precision per score band |
| 4 | `match_options.refuse_site_parts` (#56) | A few hundred pairs removed | 50 removed pairs |
| - | `match_options.weigh_identifiers_by_rarity` (#69) | Loses correct matches | Leave off; see [match-scoring.md](../docs/match-scoring.md) |

**Rule:** a switch stays on if, in a web-checked sample of added and removed pairs, precision
is at least today's (about 87% for scores 0.70 to 0.80, 97% above) and correct matches do not
fall. Otherwise it goes off and the issue stays open with the numbers.

## Results that close issues

| Issue | Close when |
|---|---|
| #51 | `run_summary.md` shows six overrides applied. The places stay in the data with confidence 0 |
| #52 | Supermarket and Department Store matches hold against December. Then remove the setting and the rows of `type_affinity_floor.csv`; keep the code for #71 |
| #53 | The closure sample was checked with the prompt in `verify-pipeline-run`, without a second pass for lack of searches |
| #54 | The README has the right three values and `version_metadata` is still null |
| #56 #57 #62 #68 | The switch passed its check and is on |
| #59 | `apply_change_detection.py --review-limit` ran, and 50 pairs just below 0.70 and 50 just above were judged |
| #63 | `id_changes` has a few hundred `element_merged` rows, and 50 of them are right |
| #72 | About 2,700 recycling centres are in the OSM snapshot, and no containers |
| #73 | `compare_crosswalk.py` ran after the OSM download. Fix `shop=tires` and `tourism=rv_pitch`, which match nothing |
| #66 | The release has both names. Close it one release later, when `conf_mean`, `conf_lower` and `conf_upper` are gone from the OSM dataset |

Also while the server is up: count buildings among the closed places in the history (#58),
and compare our labels with `basic_category` (#74).

## Tell Close.City

- `id_changes` has a new type, `element_merged`, with the same id on both sides. Nothing
  needs to change if unknown types are ignored.
- The OSM dataset has new names for its confidence columns.
- Recycling centres appear under Other Amenity.
