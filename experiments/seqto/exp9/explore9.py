"""Post-hoc check of the source flux density split. Never used to select pairs."""
from verify9 import HERE, read, public, summary


def split(pairs):
    public(pairs)
    for label, high in (("below_1_T", False), ("at_least_1_T", True)):
        rows = [row for row in pairs if (float(row["donor_T"]) >= 1.0) == high]
        families = sorted({row["group"] for row in rows})
        yield dict(summary(label, rows), families=families)


if __name__ == "__main__":
    for result in split(read(HERE / "results/pairs.csv")):
        print(result)
