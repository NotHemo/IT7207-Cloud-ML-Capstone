"""Download, checksum, inspect, split and encode the AI4I 2020 dataset."""
import io
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from src import common as c
from src import preprocessing as p

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
CSV_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
SEED = 42
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
COLOURS = {0: "#4C78A8", 1: "#D1495B"}


def fetch():
    path = c.DATA / "raw" / "ai4i2020.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read("ai4i2020.csv"))
        c.write_json(path.parent / "source.json", {"url": URL, "downloaded_utc": c.now()})
    if c.sha256(path) != CSV_SHA256:
        raise SystemExit("Checksum mismatch: this is not the dataset version used in the project.")
    return path


def counts(y):
    n1 = int(y.sum())
    return {"rows": len(y), "no_failure_0": len(y) - n1, "failure_1": n1,
            "failure_rate": round(n1 / len(y), 4)}


def inspect(df):
    failed, any_mode = df[p.TARGET] == 1, df[MODES].any(axis=1)
    return {
        "shape": list(df.shape),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows_all_columns": int(df.duplicated().sum()),
        "duplicate_rows_six_inputs": int(df.duplicated(p.RAW_FIELDS).sum()),
        "duplicate_UDI": int(df["UDI"].duplicated().sum()),
        "type_counts": df["Type"].value_counts().to_dict(),
        "class_distribution": counts(df[p.TARGET]),
        "label_audit": {
            "failure_1_but_no_mode_set": int((failed & ~any_mode).sum()),
            "failure_0_but_a_mode_set": int((~failed & any_mode).sum()),
            "note": "audit only; mode columns are never used as features",
        },
    }


def split(df):
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df[p.TARGET])
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest[p.TARGET])
    return {"train": train.sort_index(), "validation": val.sort_index(), "test": test.sort_index()}


def plots(train):
    fig, ax = plt.subplots(figsize=(6, 4))
    n = train[p.TARGET].value_counts().sort_index()
    bars = ax.bar(["0: no failure", "1: failure"], n.values, color=[COLOURS[0], COLOURS[1]])
    ax.bar_label(bars, [f"{v:,} ({v / n.sum():.1%})" for v in n.values], padding=3)
    ax.set(title="Class distribution, training split", xlabel="Machine failure", ylabel="Number of records")
    ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(c.RESULTS / "plot_class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, name, size, alpha in [(0, "0: no failure", 8, 0.25), (1, "1: failure", 18, 0.85)]:
        part = train[train[p.TARGET] == label]
        ax.scatter(part["Rotational speed [rpm]"], part["Torque [Nm]"], s=size, alpha=alpha,
                   color=COLOURS[label], label=f"{name} (n={len(part):,})", linewidths=0)
    ax.set(title="Torque against rotational speed, training split",
           xlabel="Rotational speed [rpm]", ylabel="Torque [Nm]")
    ax.legend(title="Machine failure")
    fig.tight_layout()
    fig.savefig(c.RESULTS / "plot_torque_speed.png", dpi=160)
    plt.close(fig)


def examples(test):
    """Six real test rows picked by label only (first three of each class), plus four broken copies."""
    picked = pd.concat([test[test[p.TARGET] == 1].head(3), test[test[p.TARGET] == 0].head(3)])
    valid = [{"case": f"V{n}", "row_index": int(i), "actual_class": int(row[p.TARGET]),
              "reading": row[p.RAW_FIELDS].to_dict()} for n, (i, row) in enumerate(picked.iterrows(), 1)]
    base = valid[0]["reading"]
    broken = [
        ("I1 missing field", {k: v for k, v in base.items() if k != "Torque [Nm]"}, "missing required field"),
        ("I2 unsupported Type", {**base, "Type": "X"}, "unsupported Type"),
        ("I3 non-numeric", {**base, "Rotational speed [rpm]": "abc"}, "is not numeric"),
        ("I4 non-finite", {**base, "Air temperature [K]": "Infinity"}, "is not finite")]
    c.write_json(c.ROOT / "examples" / "valid_readings.json", valid)
    c.write_json(c.ROOT / "examples" / "invalid_readings.json",
                 [{"case": n, "reading": r, "expected_error": e} for n, r, e in broken])


def main():
    path = fetch()
    df = pd.read_csv(path, encoding="utf-8-sig")
    c.RESULTS.mkdir(exist_ok=True)
    summary = inspect(df)
    parts = split(df)
    out = c.DATA / "processed"
    out.mkdir(parents=True, exist_ok=True)

    manifest = pd.concat(pd.DataFrame({"row_index": part.index, "split": name})
                         for name, part in parts.items())
    manifest.to_csv(c.RESULTS / "split_manifest.csv", index=False, lineterminator="\n")

    raw = {name: part[p.RAW_FIELDS].to_dict("records") for name, part in parts.items()}
    ranges = p.fit_ranges(raw["train"])
    for name in ("train", "validation"):  # label first, no header
        rows = [[y, *p.encode(r)] for y, r in zip(parts[name][p.TARGET], raw[name])]
        (out / f"{name}.csv").write_text(p.to_csv(rows), newline="\n")
    # Test: features for AWS and truth for evaluation are separate files in the same row order.
    (out / "test_features.csv").write_text(p.to_csv(p.encode(r) for r in raw["test"]), newline="\n")
    parts["test"][p.RAW_FIELDS].to_csv(out / "test_raw.csv", index_label="row_index")
    parts["test"][[p.TARGET]].to_csv(out / "test_truth.csv", index_label="row_index")

    c.write_json(c.ARTIFACTS / "preprocessing.json", p.schema(ranges))
    examples(parts["test"])
    plots(parts["train"])
    summary["source"] = {"url": URL, "doi": "10.24432/C5HS5C", "licence": "CC BY 4.0",
                         "csv_sha256": CSV_SHA256,
                         "downloaded_utc": c.read_json(path.parent / "source.json")["downloaded_utc"]}
    summary["split"] = {"seed": SEED, "method": "stratified 70/15/15",
                        "manifest_sha256": c.sha256(c.RESULTS / "split_manifest.csv"),
                        **{name: counts(part[p.TARGET]) for name, part in parts.items()}}
    c.public_result("data_summary.json", summary)
    print(c.json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
