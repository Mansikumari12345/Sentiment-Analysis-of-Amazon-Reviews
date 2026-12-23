"""Train, compare and save the positive/negative review sentiment model.

Run from the project root:

    python -m src.train

Steps: load data -> clean text -> TF-IDF -> train six classifiers on the same
rows -> score them on the same held-out set -> pick the best by macro F1 ->
save the model and every report this README quotes.
"""

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402

from src.data import LABELS, prepare  # noqa: E402
from src.models import FAST_MODELS, build_pipeline, model_zoo  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "Models"


def cross_validate_models(train_df: pd.DataFrame, folds: int, names=None) -> pd.DataFrame:
    """Stratified k-fold CV on the training split for the fast models.

    The tree ensembles are left out here on purpose: five folds of a 150-tree
    forest takes far longer than it tells us, and they are compared on the
    held-out set in run_comparison() anyway.
    """
    names = names or FAST_MODELS
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    rows = []
    for name in names:
        started = time.time()
        scores = cross_validate(
            build_pipeline(model_zoo()[name]),
            train_df["text"],
            train_df["sentiment"],
            cv=splitter,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
        )
        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": scores["test_accuracy"].mean(),
                "cv_accuracy_std": scores["test_accuracy"].std(),
                "cv_macro_f1_mean": scores["test_f1_macro"].mean(),
                "cv_macro_f1_std": scores["test_f1_macro"].std(),
                "seconds": round(time.time() - started, 1),
            }
        )
        print(
            f"  {name:<26} CV macro F1 {rows[-1]['cv_macro_f1_mean']:.4f} "
            f"(+/- {rows[-1]['cv_macro_f1_std']:.4f})  [{rows[-1]['seconds']}s]",
            flush=True,
        )
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False)


def run_comparison(train_df, test_df, names=None, verbose=True, partial_path=None):
    """Fit every model on the same rows and score it on the same held-out rows.

    If partial_path is given, each finished model is written to that file
    straight away, so a long run that gets interrupted does not have to start
    over: the next call skips the models already scored there.

    Returns a dict with:
      table     - one row per model: accuracy, macro F1, per-class F1, timings
      matrices  - confusion matrix per model
      best_name - model with the highest macro F1
      best_pipeline - that model, refit on the full training set
    """
    names = names or list(model_zoo().keys())
    partial_path = Path(partial_path) if partial_path else None

    results, matrices = [], {}
    if partial_path and partial_path.exists():
        saved = json.loads(partial_path.read_text())
        results = saved.get("rows", [])
        matrices = saved.get("matrices", {})
        if verbose:
            print(f"    resuming, already scored: {[r['model'] for r in results]}", flush=True)
    done = {row["model"] for row in results}

    for name in names:
        if name in done:
            continue
        pipeline = build_pipeline(model_zoo()[name])
        started = time.time()
        pipeline.fit(train_df["text"], train_df["sentiment"])
        fit_seconds = time.time() - started

        started = time.time()
        predictions = pipeline.predict(test_df["text"])
        predict_seconds = time.time() - started

        accuracy = accuracy_score(test_df["sentiment"], predictions)
        macro_f1 = f1_score(test_df["sentiment"], predictions, average="macro")
        report = classification_report(
            test_df["sentiment"], predictions, labels=LABELS,
            output_dict=True, zero_division=0,
        )
        matrices[name] = confusion_matrix(
            test_df["sentiment"], predictions, labels=LABELS
        ).tolist()

        results.append({
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "f1_negative": report["negative"]["f1-score"],
            "f1_positive": report["positive"]["f1-score"],
            "precision_negative": report["negative"]["precision"],
            "recall_negative": report["negative"]["recall"],
            "precision_positive": report["positive"]["precision"],
            "recall_positive": report["positive"]["recall"],
            "fit_seconds": round(fit_seconds, 1),
            "predict_seconds": round(predict_seconds, 1),
        })
        if verbose:
            print(
                f"  {name:<26} accuracy {accuracy:.4f}   macro F1 {macro_f1:.4f}   "
                f"fit {fit_seconds:.1f}s",
                flush=True,
            )

        if partial_path:
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            partial_path.write_text(
                json.dumps({"rows": results, "matrices": matrices}, indent=2),
                encoding="utf-8",
            )

        del pipeline, predictions
        gc.collect()  # a grown forest holds hundreds of MB; free it before the next model

    table = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    table = table.reset_index(drop=True)
    best_name = table.iloc[0]["model"]

    # Refit the winner on the full training set; deterministic seeds mean this
    # reproduces exactly the model that was just scored.
    best_pipeline = build_pipeline(model_zoo()[best_name])
    best_pipeline.fit(train_df["text"], train_df["sentiment"])

    return {
        "table": table,
        "matrices": matrices,
        "best_name": best_name,
        "best_pipeline": best_pipeline,
        "best_macro_f1": float(table.iloc[0]["macro_f1"]),
    }


def save_figures(table: pd.DataFrame, matrices: dict, best_name: str) -> None:
    """Two README images: the comparison bars and every confusion matrix."""
    # --- comparison chart ---
    ordered = table.sort_values("accuracy")
    positions = np.arange(len(ordered))
    height = 0.38
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    axis.barh(positions + height / 2, ordered["accuracy"], height,
              label="Accuracy", color="#2c7fb8")
    axis.barh(positions - height / 2, ordered["macro_f1"], height,
              label="Macro F1", color="#7fb8d9")
    axis.set_yticks(positions)
    axis.set_yticklabels(ordered["model"])
    axis.set_xlim(0.5, 1.0)
    axis.set_xlabel("score on the held-out test set")
    axis.set_title("Model comparison - same TF-IDF features, same train/test split")
    for index, row in enumerate(ordered.itertuples()):
        axis.text(row.accuracy + 0.004, index + height / 2, f"{row.accuracy:.3f}",
                  va="center", fontsize=8.5)
        axis.text(row.macro_f1 + 0.004, index - height / 2, f"{row.macro_f1:.3f}",
                  va="center", fontsize=8.5)
    axis.legend(loc="lower right", frameon=False)
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(MODELS_DIR / "model_comparison.png", dpi=170)
    plt.close(figure)

    # --- the comparison table as an image ---
    ranked = table.sort_values("macro_f1", ascending=False)
    cell_text = [
        [row.model, f"{row.accuracy:.4f}", f"{row.macro_f1:.4f}",
         f"{row.f1_negative:.4f}", f"{row.f1_positive:.4f}", f"{row.fit_seconds:.1f} s"]
        for row in ranked.itertuples()
    ]
    figure, axis = plt.subplots(figsize=(9.2, 0.44 * len(ranked) + 1.7))
    axis.axis("off")
    drawn = axis.table(
        cellText=cell_text,
        colLabels=["Model", "Accuracy", "Macro F1", "F1 negative", "F1 positive", "Fit time"],
        cellLoc="center", loc="center",
    )
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(9.5)
    drawn.scale(1, 1.5)
    for (row_index, _), cell in drawn.get_celld().items():
        if row_index == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef3")
    axis.set_title("Model comparison on the held-out test set", pad=16)
    figure.tight_layout()
    figure.savefig(MODELS_DIR / "model_comparison_table.png", dpi=170)
    plt.close(figure)

    # --- one confusion matrix per model ---
    names = list(matrices.keys())
    columns = 3
    rows = int(np.ceil(len(names) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, name in zip(axes, names):
        matrix = np.array(matrices[name])
        axis.imshow(matrix, cmap="Blues")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                colour = "white" if value > matrix.max() * 0.55 else "#222222"
                axis.text(j, i, f"{value:,}", ha="center", va="center",
                          color=colour, fontsize=10)
        axis.set_xticks(range(len(LABELS)))
        axis.set_xticklabels(LABELS)
        axis.set_yticks(range(len(LABELS)))
        axis.set_yticklabels(LABELS)
        axis.set_title(name, fontsize=10)
        axis.set_xlabel("predicted", fontsize=8)
        axis.set_ylabel("actual", fontsize=8)
        axis.tick_params(labelsize=8)
    for axis in axes[len(names):]:
        axis.axis("off")
    figure.suptitle("Confusion matrices on the held-out test set", fontsize=12)
    figure.tight_layout()
    figure.savefig(MODELS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(figure)

    # --- the winner on its own, larger ---
    best_matrix = np.array(matrices[best_name])
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    axis.imshow(best_matrix, cmap="Blues")
    for i in range(best_matrix.shape[0]):
        for j in range(best_matrix.shape[1]):
            value = best_matrix[i, j]
            colour = "white" if value > best_matrix.max() * 0.55 else "#222222"
            axis.text(j, i, f"{value:,}", ha="center", va="center",
                      color=colour, fontsize=12)
    axis.set_xticks(range(len(LABELS)))
    axis.set_xticklabels(LABELS)
    axis.set_yticks(range(len(LABELS)))
    axis.set_yticklabels(LABELS)
    axis.set_xlabel("predicted")
    axis.set_ylabel("actual")
    axis.set_title(f"Best model: {best_name}")
    figure.tight_layout()
    figure.savefig(MODELS_DIR / "confusion_matrix_best.png", dpi=170)
    plt.close(figure)


def save_artifacts(train_df, test_df, comparison, cv_table=None,
                   n_per_star=40000, folds=5, seed=42) -> dict:
    """Score the winner in detail and write every file the README quotes.

    Called by main() and by the notebook, so both produce exactly the same
    artifacts from the same run.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    table = comparison["table"]
    best_name = comparison["best_name"]
    best_pipeline = comparison["best_pipeline"]

    predictions = best_pipeline.predict(test_df["text"])
    test_accuracy = accuracy_score(test_df["sentiment"], predictions)
    test_macro_f1 = f1_score(test_df["sentiment"], predictions, average="macro")
    weighted_f1 = f1_score(test_df["sentiment"], predictions, average="weighted")
    report_text = classification_report(
        test_df["sentiment"], predictions, labels=LABELS, digits=4, zero_division=0
    )
    per_class = classification_report(
        test_df["sentiment"], predictions, labels=LABELS,
        output_dict=True, zero_division=0,
    )
    best_row = table[table["model"] == best_name].iloc[0]
    print(f"    test accuracy {test_accuracy:.4f}   macro F1 {test_macro_f1:.4f}", flush=True)

    bundle = {
        "pipeline": best_pipeline,
        "labels": LABELS,
        "model_name": best_name,
        "trained_on_rows": int(len(train_df)),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
    }
    joblib.dump(bundle, MODELS_DIR / "sentiment_model.joblib", compress=3)

    table.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
    if cv_table is not None and not cv_table.empty:
        cv_table.to_csv(MODELS_DIR / "cv_results.csv", index=False)
    (MODELS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")
    save_figures(table, comparison["matrices"], best_name)

    metrics = {
        "dataset": "SetFit/amazon_reviews_multi_en",
        "task": "binary sentiment: 1-2 stars negative, 4-5 stars positive, 3 stars dropped",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_per_star": n_per_star,
        "labels": LABELS,
        "folds": folds,
        "seed": seed,
        "train_class_counts": train_df["sentiment"].value_counts().to_dict(),
        "test_class_counts": test_df["sentiment"].value_counts().to_dict(),
        "model_comparison": table.to_dict(orient="records"),
        "cv_results": cv_table.to_dict(orient="records") if cv_table is not None and not cv_table.empty else [],
        "best_model": best_name,
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "test_weighted_f1": float(weighted_f1),
        "best_fit_seconds": float(best_row["fit_seconds"]),
        "confusion_matrices": comparison["matrices"],
        "per_class": {
            label: {
                "precision": per_class[label]["precision"],
                "recall": per_class[label]["recall"],
                "f1": per_class[label]["f1-score"],
                "support": per_class[label]["support"],
            }
            for label in LABELS
        },
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nModel comparison (held-out test set):")
    print(table.to_string(index=False))
    print("\nHeld-out test report:")
    print(report_text)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-star", type=int, default=40000,
                        help="training reviews taken per star rating (1, 2, 4, 5)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true",
                        help="skip the 5-fold cross-validation table")
    args = parser.parse_args()

    print("1/4 loading data", flush=True)
    train_df, test_df = prepare(n_per_star=args.n_per_star, seed=args.seed)
    print(f"    train rows {len(train_df)}   test rows {len(test_df)}", flush=True)
    print("    train label mix:", train_df["sentiment"].value_counts().to_dict(), flush=True)
    print("    test  label mix:", test_df["sentiment"].value_counts().to_dict(), flush=True)

    cv_table = pd.DataFrame()
    if not args.skip_cv:
        print(f"2/4 {args.folds}-fold cross-validation on the training split", flush=True)
        cv_table = cross_validate_models(train_df, args.folds)
    else:
        print("2/4 cross-validation skipped", flush=True)

    print("3/4 training and comparing every model on the held-out split", flush=True)
    comparison = run_comparison(
        train_df, test_df, partial_path=MODELS_DIR / "_comparison_partial.json"
    )
    print(f"    best model by macro F1: {comparison['best_name']}", flush=True)

    print("4/4 saving the model and the reports", flush=True)
    save_artifacts(
        train_df, test_df, comparison, cv_table,
        n_per_star=args.n_per_star, folds=args.folds, seed=args.seed,
    )


if __name__ == "__main__":
    main()
