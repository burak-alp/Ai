"""Offline range log inspection. All distances in metres and times in seconds."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
import math


@dataclass(frozen=True)
class Sample:
    time_s: float
    radar_m: float | None
    tof_m: float | None
    truth_m: float | None = None


@dataclass(frozen=True)
class Decision:
    time_s: float
    estimate_m: float | None
    state: str
    reason: str


class Monitor:
    """A causal consistency check for two co-aligned, synchronised range streams."""
    def __init__(self, tolerance=0.12, time_limit=0.25, min_pairs=3):
        if not all(math.isfinite(v) and v > 0 for v in (tolerance, time_limit)):
            raise ValueError("Limits must be positive and finite")
        if type(min_pairs) is not int or min_pairs < 1:
            raise ValueError("min_pairs must be a positive integer")
        self.tolerance = tolerance
        self.time_limit = time_limit
        self.min_pairs = min_pairs
        self.last_time = None
        self.last_pair = None
        self.run = 0

    @staticmethod
    def usable(v):
        return v is not None and math.isfinite(v) and 0.1 <= v <= 6.0

    def step(self, sample):
        t, a, b = sample.time_s, sample.radar_m, sample.tof_m
        if not math.isfinite(t) or t < 0 or (self.last_time is not None and t <= self.last_time):
            raise ValueError("Timestamps must increase and be finite and nonnegative")
        if self.last_time is not None and t - self.last_time > self.time_limit:
            self.last_pair = None
            self.run = 0
        self.last_time = t
        va, vb = self.usable(a), self.usable(b)
        if va and vb and abs(a - b) <= self.tolerance:
            self.run += 1
            if self.run < self.min_pairs:
                return Decision(t, None, "recovering", "confirming_pair")
            self.last_pair = t
            # Inverse variance weights for the illustrative 40 mm and 20 mm noise levels.
            return Decision(t, 0.2 * a + 0.8 * b, "paired", "agreement")
        self.run = 0
        if va and vb:
            self.last_pair = None
            return Decision(t, None, "unknown", "disagreement")
        if not va and not vb:
            self.last_pair = None
            return Decision(t, None, "unknown", "no_valid_sensor")
        if self.last_pair is None or t - self.last_pair > self.time_limit:
            return Decision(t, None, "unknown", "single_unconfirmed")
        return Decision(t, a if va else b, "single", "radar_only" if va else "tof_only")


def read_log(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        if not {"time_s", "radar_m", "tof_m"} <= set(rows.fieldnames or []):
            raise ValueError("Missing headers: expected time_s, radar_m, tof_m")
        for line, row in enumerate(rows, 2):
            if None in row or None in row.values():
                raise ValueError(f"Column mismatch at row {line}")
            try:
                values = [float(row[key]) if row.get(key, "").strip() else None
                          for key in ("radar_m", "tof_m", "truth_m")]
                yield Sample(float(row["time_s"]), *values)
            except ValueError as exc:
                raise ValueError(f"Malformed number at row {line}") from exc


def replay(samples):
    gate = Monitor()
    decisions, errors, radar_errors = [], [], []
    for s in samples:
        result = gate.step(s)
        decisions.append(result)
        if result.estimate_m is not None and s.truth_m is not None and math.isfinite(s.truth_m):
            errors.append(abs(result.estimate_m - s.truth_m))
            if gate.usable(s.radar_m):
                radar_errors.append(abs(s.radar_m - s.truth_m))
    if not decisions:
        raise ValueError("Empty log")
    states = Counter(d.state for d in decisions)
    available = states["paired"] + states["single"]
    summary = {"samples": len(decisions), "states": dict(states),
               "coverage_pct": round(100 * available / len(decisions), 2),
               "scored_samples": len(errors),
               "mae_mm": round(1000 * sum(errors) / len(errors), 2) if errors else None,
               "radar_scored_samples": len(radar_errors),
               "radar_mae_mm": round(1000 * sum(radar_errors) / len(radar_errors), 2)
               if radar_errors else None}
    return decisions, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("report"))
    opts = parser.parse_args()
    if opts.source.resolve() in [(opts.out / n).resolve() for n in ("decisions.csv", "summary.json")]:
        parser.error("Choose a separate output directory")
    decisions, summary = replay(read_log(opts.source))
    opts.out.mkdir(parents=True, exist_ok=True)
    with (opts.out / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(decisions[0])), lineterminator="\n")
        writer.writeheader()
        for d in decisions:
            item = asdict(d)
            if d.estimate_m is not None:
                item["estimate_m"] = round(d.estimate_m, 6)
            writer.writerow(item)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (opts.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
