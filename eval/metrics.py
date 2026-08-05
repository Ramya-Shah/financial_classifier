"""Scoring, and the shared helper that runs all three models over a split.

Run it with:

    python -m eval.metrics

Which metric, and why
---------------------
**Macro F1 is the headline.** For each class, precision is TP/(TP+FP) - of the
sentences I called negative, how many were - and recall is TP/(TP+FN) - of the
sentences that were negative, how many did I catch. F1 is their harmonic mean,
which is only high when both are. Macro F1 averages the three per-class F1
scores *unweighted*, so the 12% negative class counts exactly as much as the 60%
neutral one.

**Accuracy is reported alongside as the misleading number.** It is the fraction
of sentences classified correctly, which sounds like the obvious thing to
measure and is the wrong choice here. 60% of this dataset is neutral, so a model
that ignores its input entirely and always answers "neutral" scores 0.60
accuracy while being useless. Accuracy is a per-sentence average, so it is
dominated by whichever class is largest; macro F1 is a per-class average, so it
cannot be gamed by neglecting a rare class. The two are printed side by side
because the *gap* between them is itself a measurement - see the discussion in
results.md.

The harmonic mean, specifically: 2PR/(P+R) rather than (P+R)/2. It punishes
imbalance between the two. A model with precision 1.0 and recall 0.0 scores an
arithmetic mean of 0.5, which flatters it enormously; its harmonic mean is 0.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from data.load import LABEL_NAMES
from data.split import load_split

# Models are always reported in this order, ascending in sophistication, so
# every table in the project reads the same way.
MODEL_ORDER: tuple[str, ...] = ("tfidf_logreg", "mlp_numpy", "distilbert")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "tfidf_logreg": "TF-IDF + logistic regression",
    "mlp_numpy": "numpy MLP (frozen embeddings)",
    "distilbert": "DistilBERT (fine-tuned)",
}

# Sentences timed one at a time when measuring latency, and untimed calls made
# first to warm caches and let any lazy initialisation happen.
LATENCY_SAMPLE_SIZE = 50
LATENCY_WARMUP = 5


# --- Scoring -------------------------------------------------------------------


@dataclass
class Metrics:
    """Scores for one model on one split."""

    macro_f1: float
    """Unweighted mean of the three per-class F1 scores. The headline."""

    accuracy: float
    """Fraction of sentences correct. Reported for contrast; see module docstring."""

    per_class: pd.DataFrame
    """Precision, recall, F1 and support, indexed by label name."""

    def summary(self) -> str:
        """Return a short human-readable block of the headline numbers."""
        return (
            f"macro F1 : {self.macro_f1:.4f}\n"
            f"accuracy : {self.accuracy:.4f}\n"
            f"gap      : {self.accuracy - self.macro_f1:+.4f}"
        )


def compute_metrics(
    true_labels: np.ndarray, predicted_labels: np.ndarray
) -> Metrics:
    """Score predictions against the truth.

    Args:
        true_labels: Integer labels, shape (N,).
        predicted_labels: Integer predictions, shape (N,).

    Returns:
        A `Metrics` holding macro F1, accuracy and the per-class breakdown.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=range(len(LABEL_NAMES)),
        # A class the model never predicts scores 0 rather than raising.
        zero_division=0,
    )

    per_class = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        },
        index=list(LABEL_NAMES),
    )

    return Metrics(
        macro_f1=float(f1_score(true_labels, predicted_labels, average="macro")),
        accuracy=float(accuracy_score(true_labels, predicted_labels)),
        per_class=per_class,
    )


# --- Running the three models --------------------------------------------------


@dataclass
class ModelOutputs:
    """Everything one model produced on one split."""

    key: str
    """Short identifier, one of `MODEL_ORDER`."""

    predictions: np.ndarray
    """Predicted class ids, shape (N,)."""

    probabilities: np.ndarray
    """Class probabilities, shape (N, 3), columns ordered as `LABEL_NAMES`."""

    latency_ms: float
    """Mean wall-clock milliseconds to classify a single sentence end to end."""


def _measure_latency(predict_one, sentences: list[str]) -> float:
    """Time single-sentence prediction, the way an API would actually serve it.

    Deliberately *not* batched. Batching is much faster per sentence and is the
    right way to score a whole split, but it is not what a `POST /predict`
    endpoint handling one request at a time experiences. Batch throughput would
    make every model look better and would not answer the question the results
    table is asking.

    The timing includes the full pipeline each model needs in production - for
    the MLP that means the sentence encoder as well as the network itself, since
    a raw sentence cannot be classified without it.

    Args:
        predict_one: Callable taking a single sentence and returning anything.
        sentences: Pool of sentences to time against.

    Returns:
        Mean milliseconds per sentence.
    """
    for sentence in sentences[:LATENCY_WARMUP]:
        predict_one(sentence)

    sample = sentences[:LATENCY_SAMPLE_SIZE]
    start = time.perf_counter()
    for sentence in sample:
        predict_one(sentence)
    elapsed = time.perf_counter() - start

    return 1000.0 * elapsed / len(sample)


def run_baseline(split_name: str, sentences: list[str]) -> ModelOutputs:
    """Train the TF-IDF baseline on train and run it over `split_name`.

    Retrained here rather than loaded from disk: fitting takes about a second,
    it is fully deterministic, and it keeps the evaluation reproducible from a
    clean clone with no checkpoint to manage.

    Args:
        split_name: Split being evaluated (used only for clarity in logs).
        sentences: The sentences of that split.

    Returns:
        The model's outputs.
    """
    from models.baseline import train_baseline

    pipeline = train_baseline(load_split("train"))

    probabilities = pipeline.predict_proba(sentences)
    predictions = probabilities.argmax(axis=1)
    latency = _measure_latency(lambda s: pipeline.predict([s]), sentences)

    return ModelOutputs(
        key="tfidf_logreg",
        predictions=predictions,
        probabilities=probabilities,
        latency_ms=latency,
    )


def run_mlp(split_name: str, sentences: list[str]) -> ModelOutputs:
    """Train the numpy MLP and run it over `split_name`.

    Note this uses the network as it stands at the **final** epoch, not the
    best-scoring one. Unlike DistilBERT, the spec did not ask for checkpoint
    selection here, so none is applied; the asymmetry is flagged in results.md.

    Args:
        split_name: Split being evaluated.
        sentences: The sentences of that split.

    Returns:
        The model's outputs.
    """
    from sentence_transformers import SentenceTransformer

    from models.mlp_numpy import MLP, load_embedded_split, train

    train_inputs, train_labels = load_embedded_split("train")
    validation_inputs, validation_labels = load_embedded_split("validation")

    model = MLP()
    train(
        model,
        train_inputs,
        train_labels,
        validation_inputs,
        validation_labels,
        verbose=False,
    )

    # Cached embeddings for scoring the split - fast, and identical to what the
    # encoder would produce live.
    split_inputs, _ = load_embedded_split(split_name)
    probabilities = model.predict_probabilities(split_inputs)
    predictions = probabilities.argmax(axis=1)

    # For latency, the encoder has to run live: in production there is no cache,
    # and the encode step dominates this model's cost.
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    def predict_one(sentence: str) -> np.ndarray:
        embedding = encoder.encode(
            [sentence], normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float64)
        return model.predict_probabilities(embedding)

    latency = _measure_latency(predict_one, sentences)

    return ModelOutputs(
        key="mlp_numpy",
        predictions=predictions,
        probabilities=probabilities,
        latency_ms=latency,
    )


def run_distilbert(split_name: str, sentences: list[str]) -> ModelOutputs:
    """Load the fine-tuned DistilBERT checkpoint and run it over `split_name`.

    Loaded, not retrained - fine-tuning takes about 20 minutes on CPU, and the
    saved checkpoint is the best epoch by validation macro F1.

    Args:
        split_name: Split being evaluated.
        sentences: The sentences of that split.

    Returns:
        The model's outputs.

    Raises:
        FileNotFoundError: If no fine-tuned checkpoint exists yet.
    """
    from models.distilbert import load_finetuned, predict

    model, tokenizer, device = load_finetuned()

    probabilities = predict(sentences, model, tokenizer, device)
    predictions = probabilities.argmax(axis=1)
    latency = _measure_latency(
        lambda s: predict([s], model, tokenizer, device), sentences
    )

    return ModelOutputs(
        key="distilbert",
        predictions=predictions,
        probabilities=probabilities,
        latency_ms=latency,
    )


def run_all_models(split_name: str = "validation") -> dict[str, ModelOutputs]:
    """Run all three models over one split.

    Args:
        split_name: One of "train", "validation", "test".

    Returns:
        Dict keyed by `MODEL_ORDER` entries.
    """
    frame = load_split(split_name)
    sentences = frame["sentence"].tolist()

    runners = {
        "tfidf_logreg": run_baseline,
        "mlp_numpy": run_mlp,
        "distilbert": run_distilbert,
    }

    outputs: dict[str, ModelOutputs] = {}
    for key in MODEL_ORDER:
        print(f"  running {MODEL_DISPLAY_NAMES[key]} ...", flush=True)
        outputs[key] = runners[key](split_name, sentences)
    return outputs


# --- Reporting -----------------------------------------------------------------


def results_table(
    outputs: dict[str, ModelOutputs], true_labels: np.ndarray
) -> pd.DataFrame:
    """Build the models-as-rows, metrics-as-columns summary table.

    Args:
        outputs: Per-model outputs from `run_all_models`.
        true_labels: The split's true labels.

    Returns:
        DataFrame indexed by model display name.
    """
    rows = []
    for key in MODEL_ORDER:
        model_outputs = outputs[key]
        metrics = compute_metrics(true_labels, model_outputs.predictions)
        rows.append(
            {
                "model": MODEL_DISPLAY_NAMES[key],
                "macro F1": round(metrics.macro_f1, 4),
                "accuracy": round(metrics.accuracy, 4),
                "acc - macro F1": round(metrics.accuracy - metrics.macro_f1, 4),
                "F1 negative": round(metrics.per_class.loc["negative", "f1"], 4),
                "F1 neutral": round(metrics.per_class.loc["neutral", "f1"], 4),
                "F1 positive": round(metrics.per_class.loc["positive", "f1"], 4),
                "latency ms/sentence": round(model_outputs.latency_ms, 1),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def main() -> None:
    """CLI entry point: score all three models on a split and print the tables."""
    parser = argparse.ArgumentParser(
        description="Score all three models and print the results table.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help=(
            "Split to evaluate. Leave as validation: the test split is touched "
            "exactly once, at the very end of the project."
        ),
    )
    args = parser.parse_args()

    if args.split == "test":
        print("*** Evaluating on TEST. This is the one permitted look. ***\n")

    frame = load_split(args.split)
    true_labels = frame["label_id"].to_numpy()
    print(f"Split: {args.split} ({len(frame)} sentences)")

    outputs = run_all_models(args.split)
    print()

    print("Results")
    print("=" * 100)
    print(results_table(outputs, true_labels).to_string())
    print()

    for key in MODEL_ORDER:
        metrics = compute_metrics(true_labels, outputs[key].predictions)
        print(f"{MODEL_DISPLAY_NAMES[key]}")
        print("-" * 100)
        print(metrics.per_class.round(4).to_string())
        print()


if __name__ == "__main__":
    main()
