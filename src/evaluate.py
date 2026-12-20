"""Score the saved cloud predictions against held-out truth and check consistency."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src import common as c


def metrics(truth, predicted):
    """Metrics for failure class 1. Zero division is reported as 0."""
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel().tolist()
    kw = {"pos_label": 1, "zero_division": 0}
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": round(accuracy_score(truth, predicted), 4),
            "precision": round(precision_score(truth, predicted, **kw), 4),
            "recall": round(recall_score(truth, predicted, **kw), 4),
            "f1": round(f1_score(truth, predicted, **kw), 4)}


def plot_confusion(m, path):
    grid = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(grid, cmap="Blues", vmax=max(map(max, grid)) * 1.6)
    names = [["true negative", "false alarm (FP)"], ["missed failure (FN)", "true positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{grid[i][j]:,}\n{names[i][j]}", ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="Actual class",
           title="Deployed model, held-out test set")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    from src.baseline import majority_class
    from src.select_model import load_model, score

    manifest = c.read_json(c.ARTIFACTS / "manifest.json")
    cloud = pd.read_csv(c.RESULTS / "cloud_test_predictions.csv")
    truth = pd.read_csv(c.DATA / "processed" / "test_truth.csv")
    if cloud["row_index"].tolist() != truth["row_index"].tolist():
        raise SystemExit("Cloud predictions do not line up with the held-out rows; refusing to score them.")
    if set(cloud["model_version"]) != {manifest["model_version"]}:
        raise SystemExit("Cloud predictions came from a different model version.")
    y = truth["Machine failure"]

    # Consistency: the same saved booster, loaded locally, on the same rows.
    local = score(load_model(), c.DATA / "processed" / "test_features.csv", label=False)
    local_class = (local >= manifest["threshold"]).astype(int)
    table = pd.DataFrame({"row_index": cloud["row_index"], "actual": y, "cloud_score": cloud["score"],
                          "local_score": local, "abs_difference": (cloud["score"] - local).abs(),
                          "cloud_class": cloud["predicted_class"], "local_class": local_class})
    table["match"] = table["cloud_class"] == table["local_class"]
    cases = pd.read_csv(c.RESULTS / "case_results.csv")
    six = cases["row_index"].dropna().astype(int).tolist()
    table[table["row_index"].isin(six)].to_csv(c.RESULTS / "consistency_six_cases.csv", index=False)

    deployed = metrics(y, cloud["predicted_class"])
    majority = majority_class()
    result = {
        "source": "scores returned by the deployed SageMaker model",
        "model_version": manifest["model_version"], "threshold": manifest["threshold"], "records": len(y),
        "deployed_model": deployed,
        "majority_baseline": {"always_predicts": majority, **metrics(y, [majority] * len(y))},
        "consistency": {"rows_compared": len(table), "class_mismatches": int((~table["match"]).sum()),
                        "max_abs_score_difference": float(table["abs_difference"].max())},
    }
    c.public_result("evaluation.json", result)
    plot_confusion(deployed, c.RESULTS / "plot_confusion_matrix.png")
    print(c.json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
