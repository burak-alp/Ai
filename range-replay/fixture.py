"""Generate the deterministic two-channel demo log with isolated fault windows."""
import csv
import math
import random


def rows():
    rng = random.Random(41)
    for i in range(240):
        t = i / 20
        truth = 1.45 + 0.22 * math.cos(t * 0.8) - 0.018 * t
        def noise(sigma):
            return round(truth + rng.gauss(0, sigma), 6)
        radar, tof = noise(0.04), noise(0.02)
        fault = "nominal"
        if 38 <= i < 48:
            tof, fault = None, "optical_dropout"
        elif 88 <= i < 102:
            tof, fault = round(tof + 0.55, 6), "optical_bias"
        elif 145 <= i < 157:
            radar, tof, fault = None, None, "both_missing"
        elif 195 <= i < 206:
            radar, fault = 9.0, "radar_out_of_range"
        yield [t, radar, tof, round(truth, 6), fault]


if __name__ == "__main__":
    with open("synthetic.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["time_s", "radar_m", "tof_m", "truth_m", "injected_fault"])
        writer.writerows(rows())
