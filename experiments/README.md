# Experiments

Evaluation experiments for the SO-101 vials-to-rack task. Each experiment
directory contains a report, the exact commands, the environment/model
metadata, the structured results (`run.json`, `episodes.csv`, `summary.txt`)
and a condensed process log.

| Date | Experiment | Policy | Episodes | Success | Status |
|---|---|---|---:|---:|---|
| 2026-11-28 | [Vials-to-Rack baseline](2026-11-28_vials_rack_left_baseline/README.md) | GR00T N1.7 local checkpoint (step 10000) | 100 | 44.0% | completed |

## Success metric

The 2026-11-28 baseline uses the strict evaluation criteria:

- no vial is pre-placed in the rack at reset (`rack_placement_prob=0.0`);
- a vial must have been lifted above `min_lift_height=0.10 m` while in contact
  before it can count as placed;
- the remaining conditions are: vertical vial, inside the rack bounds, recent
  jaw contact, released, and confirmed for 25 consecutive steps.

Older results may use looser criteria and are not directly comparable.
