"""Confusion matrices for all three models.

Run it with:

    python -m eval.confusion

A confusion matrix is a 3x3 grid: rows are the true label, columns are what the
model predicted. The diagonal is correct answers; everything off it is a
specific, named mistake. It answers the question a single score cannot - *which*
errors is the model making. "Called it neutral when it was negative" and "called
it negative when it was positive" are both one point of macro F1, but they are
very different failures for a financial application.

Cells are annotated with the raw count and, underneath, that count as a
percentage of the true-class row. Row-normalising matters here because the
classes are so unbalanced: 40 mistakes out of 380 neutral sentences and 40 out
of 77 negative ones are the same number and wildly different failures. The row
percentages on the diagonal are exactly the per-class recall.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from data.load import LABEL_NAMES
from data.split import load_split
from eval.metrics import (
    MODEL_DISPLAY_NAMES,
    MODEL_ORDER,
    ModelOutputs,
    run_all_models,
)

FIGURES_DIR = Path(__file__).parent.parent / "figures"


def plot_confusion_matrices(
    outputs: dict[str, ModelOutputs],
    true_labels: np.ndarray,
    destination: Path,
    split_name: str = "validation",
) -> None:
    """Draw all three confusion matrices side by side and save as one PNG.

    Args:
        outputs: Per-model outputs from `run_all_models`.
        true_labels: The split's true labels.
        destination: PNG path to write; parent directory is created.
        split_name: Split name, used in the figure title.
    """
    import matplotlib

    # Non-interactive backend: writes files without needing a display.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axes_row = plt.subplots(1, len(MODEL_ORDER), figsize=(16, 5.2))

    for axes, key in zip(axes_row, MODEL_ORDER):
        counts = confusion_matrix(
            true_labels,
            outputs[key].predictions,
            labels=range(len(LABEL_NAMES)),
        )
        # Each row divided by its own total, giving per-true-class proportions.
        # keepdims lets the (3, 1) row totals broadcast across the columns.
        row_proportions = counts / counts.sum(axis=1, keepdims=True)

        image = axes.imshow(row_proportions, cmap="Blues", vmin=0.0, vmax=1.0)

        for row in range(len(LABEL_NAMES)):
            for column in range(len(LABEL_NAMES)):
                # White text on the dark high-value cells, black on pale ones.
                colour = "white" if row_proportions[row, column] > 0.5 else "black"
                axes.text(
                    column,
                    row,
                    f"{counts[row, column]}\n{100 * row_proportions[row, column]:.1f}%",
                    ha="center",
                    va="center",
                    color=colour,
                    fontsize=11,
                )

        axes.set_xticks(range(len(LABEL_NAMES)), LABEL_NAMES)
        axes.set_yticks(range(len(LABEL_NAMES)), LABEL_NAMES)
        axes.set_xlabel("predicted")
        axes.set_ylabel("true")
        axes.set_title(MODEL_DISPLAY_NAMES[key], fontsize=11)

    figure.suptitle(
        f"Confusion matrices, {split_name} split "
        f"(cell = count, and share of the true-class row)",
        fontsize=13,
    )
    figure.colorbar(
        image,
        ax=axes_row,
        fraction=0.02,
        pad=0.02,
        label="share of true-class row",
    )
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)


def describe_confusions(
    outputs: dict[str, ModelOutputs], true_labels: np.ndarray
) -> None:
    """Print each model's single most common off-diagonal mistake.

    Args:
        outputs: Per-model outputs from `run_all_models`.
        true_labels: The split's true labels.
    """
    for key in MODEL_ORDER:
        counts = confusion_matrix(
            true_labels, outputs[key].predictions, labels=range(len(LABEL_NAMES))
        )
        # Zero the diagonal so argmax finds the largest *error* cell.
        errors = counts.copy()
        np.fill_diagonal(errors, 0)
        true_index, predicted_index = np.unravel_index(errors.argmax(), errors.shape)

        print(f"{MODEL_DISPLAY_NAMES[key]}")
        print(f"  total errors      : {errors.sum()} / {counts.sum()}")
        print(
            f"  most common error : true {LABEL_NAMES[true_index]} -> predicted "
            f"{LABEL_NAMES[predicted_index]} ({errors[true_index, predicted_index]} times)"
        )
        print()


def main() -> None:
    """CLI entry point: run all three models and write the confusion matrices."""
    parser = argparse.ArgumentParser(
        description="Plot confusion matrices for all three models.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help="Split to evaluate (default: validation).",
    )
    args = parser.parse_args()

    frame = load_split(args.split)
    true_labels = frame["label_id"].to_numpy()
    print(f"Split: {args.split} ({len(frame)} sentences)")

    outputs = run_all_models(args.split)
    print()

    describe_confusions(outputs, true_labels)

    destination = FIGURES_DIR / f"confusion_matrices_{args.split}.png"
    plot_confusion_matrices(outputs, true_labels, destination, args.split)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
