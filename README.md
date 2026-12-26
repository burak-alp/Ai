# Robotics data • Range sensor replay

**Python · Time-series validation · Sensor fusion**

Can a robot tell when a range estimate is unreliable? This small offline experiment pairs synchronized radar and optical readings, injects four types of failure and records a reason for every estimate it withholds.

[![Radar and ToF replay with explicit gaps](range-replay/results.svg)](range-replay/)

[Reproduce the test](range-replay/README.md) · [Inspect 240 decisions](range-replay/report/decisions.csv) · [Read the monitor](range-replay/replay.py)

## Quick start

```bash
cd range-replay
python -m unittest -v
python replay.py synthetic.csv --out report
```

Python 3.10 or later is sufficient. The fixture uses synthetic measurements. It includes reference distances for scoring, and the tests check that removing these labels leaves the decisions unchanged.
