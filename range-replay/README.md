# Range replay • radar and time-of-flight sensors

When two measurements disagree, blindly averaging them can produce a plausible distance that neither sensor observed. This Python example records a reason for each accepted, degraded or withheld estimate.

![Time series of the two-channel replay with four injected faults](results.svg)

[Monitor](replay.py) · [Example log](synthetic.csv) · [Decisions](report/decisions.csv) · [Summary](report/summary.json) · [Tests](test_replay.py)

## Run offline

Use Python 3.10 or later from this folder. The example has no third-party dependencies.

```bash
python -m unittest -v
python fixture.py
python replay.py synthetic.csv --out report
```

The fixture writes a deterministic 12-second log at 20 Hz. For your own log, keep `time_s,radar_m,tof_m` as the first three column names. Distances are in metres. Leave missing values empty. Optional `truth_m` enables error scoring. The decision code never uses ground truth or injected fault labels.

## Decision rules

| State | Condition | Output |
| --- | --- | --- |
| Paired | Three successive valid pairs within 0.12 m | Weighted mean, 20% radar and 80% ToF |
| Single | One valid stream within 250 ms of a confirmed pair | Current measurement from that stream |
| Recovering | Agreement has resumed, confirmation is pending | Empty |
| Unknown | Disagreement, no usable reading or expired single stream | Empty |

The illustrative weights follow the inverse variances of the two simulated noise levels, 40 mm and 20 mm. Both channels use the same 0.1–6.0 m gate. Disagreement clears permission to use one stream. A timestamp jump over 250 ms restarts confirmation. A repeated or decreasing timestamp fails validation.

## Results and limits

The fixture injects optical dropout, optical bias, total signal loss and an out-of-range radar reading. The monitor emitted **187 estimates from 240 samples** with **15.97 mm mean absolute error** on those 187 estimates. The other 53 rows preserve missing data explicitly. The single-channel metric in the JSON covers only its own valid subset, so it should not be used as a like-for-like comparison.

The monitor assumes aligned sensors and synchronized timestamps. It cannot detect a shared bias or distinguish a reflective surface from every other fault. This is an offline data-quality exercise. It contains no flight commands or validated hardware thresholds.
