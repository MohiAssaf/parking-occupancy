import csv
from collections import defaultdict
from pathlib import Path

CSV_PATH = Path("data") / "features.csv"


def main():
    groups = defaultdict(list)
    dates = defaultdict(set)

    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["lot"], row["weather"], row["split"], row["occupied"])
            groups[key].append((float(row["edge_density"]), float(row["brightness_std"])))
            dates[(row["lot"], row["split"])].add(row["date"])

    print(
        f"{'lot':<7} {'weather':<7} {'split':<5} {'label':<8} "
        f"{'spots':>7} {'edges':>7} {'spread':>7}"
    )
    for key in sorted(groups):
        lot, weather, split, occupied = key
        values = groups[key]
        label = "occupied" if occupied == "1" else "free"
        avg_edge = sum(v[0] for v in values) / len(values) * 100
        avg_spread = sum(v[1] for v in values) / len(values)
        print(
            f"{lot:<7} {weather:<7} {split:<5} {label:<8} {len(values):>7} "
            f"{avg_edge:>6.1f}% {avg_spread:>7.1f}"
        )

    print()
    for lot in sorted({lot for lot, _ in dates}):
        train, test = dates[(lot, "train")], dates[(lot, "test")]
        overlap = train & test
        print(
            f"{lot}: {len(train)} train days, {len(test)} test days, "
            f"shared days: {len(overlap)} {'OK' if not overlap else 'LEAK!'}"
        )


if __name__ == "__main__":
    main()
