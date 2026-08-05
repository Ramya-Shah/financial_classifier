"""Baseline model: TF-IDF features into logistic regression.

This is the number the other two models have to beat. It is deliberately the
simplest thing that could work, and it is not a strawman - on short, fairly
formulaic text like financial news headlines, "which words are present" carries
a lot of the sentiment signal, and a linear model over word counts picks up most
of it. If DistilBERT cannot beat this by a worthwhile margin, that is a real
finding about the task, not a failure of the experiment.

Run it with:

    python -m models.baseline

How the two pieces work
-----------------------
**TF-IDF** turns a sentence into a fixed-length vector of numbers, because a
logistic regression cannot consume text. Every distinct term in the training
vocabulary gets one position in that vector, and the value at that position is
the product of two factors:

  * **TF (term frequency)** - how often the term occurs in *this* sentence.
    A sentence mentioning "loss" twice scores higher on "loss" than one
    mentioning it once.

  * **IDF (inverse document frequency)** - log(N / number of documents
    containing the term), i.e. how rare the term is across the *whole training
    corpus*. This is the important half. "the" appears in nearly every sentence,
    so its IDF is near zero and it is crushed towards irrelevance. "impairment"
    appears in a handful, so its IDF is high and its presence counts for a lot.
    The effect is to automatically down-weight common filler words without
    needing a hand-written stopword list.

The vector is very wide (one dimension per vocabulary term) and almost entirely
zeros, since any one sentence uses a few dozen of the tens of thousands of known
terms. scikit-learn stores it as a sparse matrix, which keeps only the non-zero
entries.

**Logistic regression** learns one weight per term per class - here a 3 x V
matrix, V being the vocabulary size. To classify a sentence it takes the
weighted sum of the terms present, once per class, producing three scores, and
softmax turns those into three probabilities summing to 1. Training adjusts the
weights to make the probability assigned to the correct label as high as
possible. Because there is exactly one weight per term per class, the model is
fully readable: printing the highest-weighted terms for a class shows literally
what it learned, which is what `top_features_per_class` below does.

Note what this representation throws away: word order beyond the bigrams, and
any notion that two different words might mean similar things. "profit" and
"earnings" are as unrelated to this model as "profit" and "kangaroo". Steps 3
and 4 are about buying those two things back.
"""

from __future__ import annotations

import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from data.load import LABEL_NAMES
from data.split import load_split

# --- Hyperparameters -----------------------------------------------------------

# Unigrams and bigrams: single words plus adjacent word pairs. Bigrams are what
# let the model represent "not profitable" or "operating loss" as their own
# features rather than as unrelated single words. They cost a much larger
# vocabulary in return.
NGRAM_RANGE = (1, 2)

# Ignore any term appearing in fewer than this many training documents. A term
# seen exactly once cannot be distinguished from noise - the model would happily
# assign it a large weight explaining that single sentence, which is overfitting
# and does nothing at prediction time. Dropping them also roughly halves the
# vocabulary, mostly by discarding one-off bigrams.
MIN_DF = 2

# Iterations for the optimiser. The default (100) is not enough for a problem
# this wide and emits a convergence warning.
MAX_ITER = 1000

# Inverse regularisation strength for logistic regression. Smaller = stronger
# penalty on large weights. 1.0 is scikit-learn's default and is left alone:
# tuning it is model selection, and there is no reason to spend validation
# budget on the baseline.
C = 1.0

RANDOM_STATE = 42


def build_pipeline(
    ngram_range: tuple[int, int] = NGRAM_RANGE,
    min_df: int = MIN_DF,
) -> Pipeline:
    """Construct the untrained TF-IDF -> logistic regression pipeline.

    A `Pipeline` chains the two stages so that `.fit` fits both and `.predict`
    applies both. This is not cosmetic: it guarantees the IDF statistics are
    computed on the training data only and then *reused* unchanged on validation
    and test. Fitting the vectoriser on all the data before splitting would let
    corpus statistics from the held-out sentences influence the features, which
    is a subtle and very common form of leakage.

    Args:
        ngram_range: (min_n, max_n) sizes of word n-grams to extract.
        min_df: Minimum number of training documents a term must appear in.

    Returns:
        An unfitted scikit-learn Pipeline.
    """
    vectoriser = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        # Lowercase everything, so "Profit" and "profit" are one feature.
        lowercase=True,
        # No stopword list. TF-IDF already discounts ubiquitous words via IDF,
        # and stock stopword lists delete "not", "no" and "against" - exactly
        # the words that flip sentiment.
        stop_words=None,
    )

    classifier = LogisticRegression(
        max_iter=MAX_ITER,
        C=C,
        random_state=RANDOM_STATE,
        # Re-weight each class in the loss by the inverse of its frequency, so
        # the 514 negative sentences carry the same total influence as the 2,529
        # neutral ones. Without this the cheapest way for the optimiser to lower
        # the loss is to lean towards neutral, which is precisely the failure
        # macro F1 is designed to expose.
        class_weight="balanced",
    )

    return Pipeline([("tfidf", vectoriser), ("classifier", classifier)])


def train_baseline(train: pd.DataFrame) -> Pipeline:
    """Fit the baseline pipeline on the training split.

    Args:
        train: DataFrame with "sentence" and "label_id" columns.

    Returns:
        The fitted Pipeline.
    """
    pipeline = build_pipeline()
    pipeline.fit(train["sentence"], train["label_id"])
    return pipeline


def top_features_per_class(pipeline: Pipeline, n: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Return the terms with the largest positive weight for each class.

    For multiclass logistic regression, `coef_` has shape (n_classes, n_terms):
    one weight per term per class. A large positive weight for term t and class c
    means "seeing t pushes this sentence towards c". Sorting each row gives the
    most characteristic vocabulary of that class, which is a direct readout of
    what the model learned.

    A caveat worth knowing: these are the strongest *evidence* terms, not the
    most frequent ones, and a high weight on a rare term can reflect a quirk of
    the training set rather than a real pattern.

    Args:
        pipeline: A fitted pipeline from `train_baseline`.
        n: How many terms to return per class.

    Returns:
        Dict mapping label name to a list of (term, weight), highest first.
    """
    vectoriser: TfidfVectorizer = pipeline.named_steps["tfidf"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]

    terms = vectoriser.get_feature_names_out()

    top: dict[str, list[tuple[str, float]]] = {}
    for row_index, class_id in enumerate(classifier.classes_):
        weights = classifier.coef_[row_index]
        # argsort is ascending, so the last n entries are the largest; reverse
        # them so the strongest term comes first.
        strongest = weights.argsort()[-n:][::-1]
        top[LABEL_NAMES[class_id]] = [
            (terms[i], float(weights[i])) for i in strongest
        ]
    return top


def evaluate(pipeline: Pipeline, frame: pd.DataFrame) -> dict[str, float]:
    """Score a fitted pipeline on a split.

    Args:
        pipeline: A fitted pipeline.
        frame: DataFrame with "sentence" and "label_id".

    Returns:
        Dict with "macro_f1" and "accuracy".
    """
    predictions = pipeline.predict(frame["sentence"])
    return {
        "macro_f1": float(f1_score(frame["label_id"], predictions, average="macro")),
        "accuracy": float(accuracy_score(frame["label_id"], predictions)),
    }


def main() -> None:
    """CLI entry point: train on train, report on validation, show top features."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the TF-IDF + logistic regression baseline.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="How many top-weighted features to print per class (default: 15).",
    )
    args = parser.parse_args()

    train = load_split("train")
    validation = load_split("validation")
    print(f"Train: {len(train)} sentences   Validation: {len(validation)} sentences")

    pipeline = train_baseline(train)

    vectoriser: TfidfVectorizer = pipeline.named_steps["tfidf"]
    print(
        f"Vocabulary: {len(vectoriser.get_feature_names_out())} terms "
        f"(unigrams + bigrams, min_df={MIN_DF})"
    )
    print()

    scores = evaluate(pipeline, validation)
    print("Validation results")
    print("-" * 68)
    print(f"macro F1 : {scores['macro_f1']:.4f}   <-- headline metric")
    print(f"accuracy : {scores['accuracy']:.4f}   (reported for contrast only)")
    print()

    predictions = pipeline.predict(validation["sentence"])
    print("Per-class breakdown (validation)")
    print("-" * 68)
    print(
        classification_report(
            validation["label_id"],
            predictions,
            target_names=LABEL_NAMES,
            digits=3,
            zero_division=0,
        )
    )

    print(f"Top {args.top_n} highest-weighted features per class")
    print("-" * 68)
    top = top_features_per_class(pipeline, n=args.top_n)
    for label in LABEL_NAMES:
        print(f"\n[{label}]")
        for rank, (term, weight) in enumerate(top[label], start=1):
            print(f"  {rank:>2}. {term:<28} {weight:+.3f}")

    print()
    print("Reminder: the test split has still not been touched.")


if __name__ == "__main__":
    main()
