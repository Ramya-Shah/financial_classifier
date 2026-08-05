"""The 20 worst misclassifications of the best model, bucketed by cause.

Run it with:

    python -m eval.error_analysis

"Worst" means ranked by the probability the model assigned to its **wrong**
answer, highest first. That is a more useful ordering than picking errors at
random: a mistake made at 51% confidence is the model correctly signalling that
the sentence is hard, and a well-calibrated system could route it to a human. A
mistake made at 99% confidence is the model being confidently, silently wrong,
which is the failure mode that actually causes damage downstream. Sorting this
way puts the dangerous errors at the top.

The buckets below were assigned by reading all twenty sentences, not by a
keyword heuristic. They are keyed by row index into the committed validation
split, which is stable because the split is committed - so this file stays
reproducible, and a sentence the model stops getting wrong simply drops out of
the listing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.load import LABEL_NAMES
from data.split import load_split
from eval.metrics import MODEL_DISPLAY_NAMES, run_all_models

N_WORST = 20

# The best model by validation macro F1. The error analysis is about what is
# still hard *after* everything the project has tried.
ANALYSIS_MODEL = "distilbert"

OUTPUT_PATH = Path(__file__).parent.parent / "figures" / "worst_errors.md"


@dataclass(frozen=True)
class Bucket:
    """One named cause of error."""

    key: str
    title: str
    description: str


# SPEC.md suggested four causes: negation, hedged or forward-looking language,
# sentiment that depends on whose side you are on, and genuinely ambiguous
# labels. All four are present. But they only accounted for seven of the twenty
# errors, so three further buckets were added to describe what is actually
# there rather than force the sentences into categories that did not fit -
# "implicit" in particular turned out to be the single largest cause.
BUCKETS: tuple[Bucket, ...] = (
    Bucket(
        "implicit",
        "Sentiment is present but never lexicalised",
        "Nothing in the sentence is an obvious sentiment word. Recovering the "
        "label needs world knowledge - that ending contracts means layoffs, "
        "that an expansion strategy is good news - rather than reading.",
    ),
    Bucket(
        "mixed",
        "Mixed signals inside one sentence",
        "The sentence reports movement in both directions at once, and the "
        "gold label is the net effect rather than either half.",
    ),
    Bucket(
        "negation",
        "Negation and polarity inversion",
        "A directional word is present but attached to something that flips "
        "its meaning, so the surface vocabulary points the wrong way.",
    ),
    Bucket(
        "false_cue",
        "Directional vocabulary carrying no sentiment",
        "A word like 'increased' or 'growth' appears in a purely factual or "
        "procedural statement, and the model reads sentiment into it that the "
        "annotators did not.",
    ),
    Bucket(
        "hedged",
        "Hedged and forward-looking language",
        "The sentence describes an expectation, target or possibility rather "
        "than a fact that has happened.",
    ),
    Bucket(
        "perspective",
        "Sentiment depends on whose side you are on",
        "The event is good for one party and bad for another, and the "
        "annotator's choice of viewpoint is not recoverable from the text.",
    ),
    Bucket(
        "ambiguous",
        "Genuinely ambiguous or arguable labels",
        "Reasonable annotators could disagree, or the gold label looks hard to "
        "defend on the text alone.",
    ),
)

BUCKET_BY_KEY = {bucket.key: bucket for bucket in BUCKETS}

# Row index in data/splits/validation.csv -> bucket key. Assigned by hand after
# reading each sentence; see the module docstring.
BUCKET_ASSIGNMENTS: dict[int, str] = {
    591: "implicit",     # bare figures; "positive" needs comparing the two
    306: "implicit",     # ending 96 contracts, stated administratively
    431: "implicit",     # "part of its strategy for expansion"
    542: "implicit",     # "combine and renew the contents and functionality"
    323: "implicit",     # "the main strength ... lies in merging the know-how"
    30: "implicit",      # "very interested in Glaston's solar energy projects"
    631: "implicit",     # appointing a distributor, i.e. expansion
    342: "mixed",        # one brewer's sales fell, another's jumped
    613: "mixed",        # Finland down, abroad up, total up 0.2%
    141: "mixed",        # one stock up, two down, in one market report
    73: "mixed",         # S&P "sell" against Nordea and UBS "buy"
    184: "negation",     # "Operating loss increased" - growth of a bad thing
    16: "negation",      # "expecting a poor performance" is the foil, not the news
    150: "false_cue",    # "increased its stake" - an ownership fact
    552: "false_cue",    # "sales growth" inside an accounting-comparability note
    310: "hedged",       # "aims to expand" - an intention, not an outcome
    541: "hedged",       # expects a slight increase, then disclaims the forecast
    303: "perspective",  # steel prices rose: good for sellers, bad for buyers
    520: "perspective",  # efficiency programmes: good for margins, bad for staff
    475: "ambiguous",    # "turned a EUR120m profit" labelled neutral
}


@dataclass
class Error:
    """One misclassified sentence."""

    row_index: int
    sentence: str
    true_label: str
    predicted_label: str
    confidence: float
    """Probability the model put on its (wrong) predicted class."""

    bucket_key: str | None


def find_worst_errors(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    frame: pd.DataFrame,
    n: int = N_WORST,
) -> list[Error]:
    """Return the n misclassifications with the highest confidence in the wrong class.

    Args:
        probabilities: Class probabilities, shape (N, 3).
        predictions: Predicted class ids, shape (N,).
        frame: The split's DataFrame, with "sentence" and "label_id".
        n: How many errors to return.

    Returns:
        List of `Error`, most confidently wrong first.
    """
    true_labels = frame["label_id"].to_numpy()
    is_wrong = predictions != true_labels
    wrong_indices = np.flatnonzero(is_wrong)

    # Confidence in the predicted class, for the wrong ones only.
    confidences = probabilities[wrong_indices, predictions[wrong_indices]]

    # argsort ascending, reversed -> most confident first.
    ranked = wrong_indices[confidences.argsort()[::-1]][:n]

    return [
        Error(
            row_index=int(index),
            sentence=frame["sentence"].iloc[index],
            true_label=LABEL_NAMES[true_labels[index]],
            predicted_label=LABEL_NAMES[predictions[index]],
            confidence=float(probabilities[index, predictions[index]]),
            bucket_key=BUCKET_ASSIGNMENTS.get(int(index)),
        )
        for index in ranked
    ]


def render_markdown(errors: list[Error], model_key: str) -> str:
    """Render the ranked errors as a markdown document.

    Args:
        errors: Ranked errors from `find_worst_errors`.
        model_key: Which model these came from.

    Returns:
        The markdown text.
    """
    lines = [
        f"# The {len(errors)} worst misclassifications",
        "",
        f"Model: **{MODEL_DISPLAY_NAMES[model_key]}**, validation split.",
        "Ranked by the probability assigned to the wrong answer, highest first.",
        "",
        "| # | conf. | true | predicted | bucket | sentence |",
        "|---|---|---|---|---|---|",
    ]
    for rank, error in enumerate(errors, start=1):
        bucket = error.bucket_key or "_unassigned_"
        # Escape pipes so a sentence containing one cannot break the table.
        sentence = error.sentence.replace("|", "\\|")
        lines.append(
            f"| {rank} | {error.confidence:.3f} | {error.true_label} | "
            f"{error.predicted_label} | {bucket} | {sentence} |"
        )
    lines.append("")
    return "\n".join(lines)


def print_by_bucket(errors: list[Error]) -> None:
    """Print the errors grouped by their assigned cause.

    Args:
        errors: Ranked errors from `find_worst_errors`.
    """
    for bucket in BUCKETS:
        members = [error for error in errors if error.bucket_key == bucket.key]
        if not members:
            continue
        print(f"## {bucket.title}  ({len(members)}/{len(errors)})")
        print(f"   {bucket.description}")
        print()
        for error in members:
            print(
                f"   [{error.confidence:.3f}] true {error.true_label} -> "
                f"predicted {error.predicted_label}"
            )
            print(f"     {error.sentence}")
            print()

    unassigned = [error for error in errors if error.bucket_key is None]
    if unassigned:
        print(f"## Unassigned  ({len(unassigned)}/{len(errors)})")
        print()
        for error in unassigned:
            print(
                f"   [{error.confidence:.3f}] true {error.true_label} -> "
                f"predicted {error.predicted_label}  (row {error.row_index})"
            )
            print(f"     {error.sentence}")
            print()


def main() -> None:
    """CLI entry point: find, save and print the worst misclassifications."""
    parser = argparse.ArgumentParser(
        description="Show the worst misclassifications of the best model.",
    )
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--n", type=int, default=N_WORST)
    args = parser.parse_args()

    frame = load_split(args.split)
    outputs = run_all_models(args.split)[ANALYSIS_MODEL]

    errors = find_worst_errors(
        outputs.probabilities, outputs.predictions, frame, args.n
    )

    total_errors = int((outputs.predictions != frame["label_id"].to_numpy()).sum())
    print()
    print(
        f"{total_errors} errors on {len(frame)} {args.split} sentences; "
        f"showing the {len(errors)} most confident."
    )
    print()
    print_by_bucket(errors)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(render_markdown(errors, ANALYSIS_MODEL), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
