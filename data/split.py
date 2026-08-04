"""Create the committed train/validation/test splits.

Financial PhraseBank ships as one undivided pile of sentences - it has no
official train/test split. So we make our own, and commit it, so that every
number reported anywhere in this project can be reproduced exactly from a clean
clone. If the split were regenerated on the fly, a change in library version or
platform could silently reshuffle it and no two results would be comparable.

Three properties matter here.

**Stratified.** The label distribution is very uneven - roughly 60% neutral,
28% positive, 12% negative. A plain random split would let those proportions
drift between splits by chance, and with only ~500 negative sentences in total,
the validation set could end up with noticeably more or fewer negatives than the
training set. Stratifying forces each split to carry (as close as rounding
allows) the same class proportions as the whole dataset, which makes per-class
metrics far more stable.

**Fixed seed.** The shuffle is seeded, so the split is deterministic.

**Deduplicated first.** `data/load.py` removes repeated sentences before we get
here. That ordering is essential: deduplicating *after* splitting would leave
copies of the same sentence in different splits, which is label leakage.

Split sizes are 70% train / 15% validation / 15% test.

Test set discipline
-------------------
The test set is written here and then not touched until the very end of the
project. Every decision - which model, which hyperparameters, whether a change
helped - is made on the validation set. The reason is that the test set only
estimates real-world performance for as long as it has had no influence on the
model. Check it repeatedly and pick the best result, and you have fitted your
choices to it; the score stops being an honest estimate and becomes an optimistic
one. Validation is the set we are allowed to overfit to, which is exactly why we
keep a second, untouched one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from data.load import DEFAULT_CONFIG, LABEL_NAMES, class_distribution, load_phrasebank

# Where the committed splits live.
SPLITS_DIR = Path(__file__).parent / "splits"

# Fractions of the full deduplicated dataset.
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15

# Any fixed integer works; 42 is conventional. What matters is that it never
# changes, not what it is.
DEFAULT_SEED = 42

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")


def stratified_split(
    frame: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    test_fraction: float = TEST_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> dict[str, pd.DataFrame]:
    """Split into train/validation/test, preserving class proportions.

    scikit-learn's `train_test_split` only cuts a frame in two, so we call it
    twice. The second call needs care: after removing the test set we are left
    with only (1 - test_fraction) of the data, so to end up with
    `validation_fraction` *of the original*, the validation slice must be that
    fraction of what remains. With 15/15 that is 0.15 / 0.85 = 0.1765, not 0.15.
    Passing 0.15 here is a common and easily missed off-by-a-bit bug.

    Args:
        frame: Deduplicated DataFrame with "sentence", "label", "label_id".
        seed: Random seed controlling the shuffle.
        test_fraction: Fraction of the whole dataset held out as test.
        validation_fraction: Fraction of the whole dataset used for validation.

    Returns:
        Dict mapping "train"/"validation"/"test" to DataFrames.
    """
    # First cut: hold out the test set. `stratify` tells sklearn to sample within
    # each label group separately, which is what preserves the proportions.
    train_and_validation, test = train_test_split(
        frame,
        test_size=test_fraction,
        random_state=seed,
        stratify=frame["label_id"],
        shuffle=True,
    )

    # Second cut: carve validation out of what is left, rescaling as explained
    # in the docstring above.
    validation_share_of_remainder = validation_fraction / (1.0 - test_fraction)
    train, validation = train_test_split(
        train_and_validation,
        test_size=validation_share_of_remainder,
        random_state=seed,
        stratify=train_and_validation["label_id"],
        shuffle=True,
    )

    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def assert_no_overlap(splits: dict[str, pd.DataFrame]) -> None:
    """Fail loudly if any sentence appears in more than one split.

    Deduplication should already guarantee this, so this is a safety net rather
    than a fix. It is here because leakage is the kind of bug that does not
    announce itself - it just makes the results look good - so it is worth an
    assertion that would catch it if the loading code ever regressed.

    Args:
        splits: Dict of split name to DataFrame.

    Raises:
        AssertionError: If two splits share a sentence.
    """
    sentence_sets = {
        name: set(frame["sentence"]) for name, frame in splits.items()
    }
    for first in SPLIT_NAMES:
        for second in SPLIT_NAMES:
            if first >= second:
                continue  # Compare each unordered pair once.
            shared = sentence_sets[first] & sentence_sets[second]
            assert not shared, (
                f"Label leakage: {len(shared)} sentence(s) appear in both "
                f"{first!r} and {second!r}. Example: {next(iter(shared))!r}"
            )


def save_splits(splits: dict[str, pd.DataFrame], splits_dir: Path = SPLITS_DIR) -> None:
    """Write each split to `splits_dir` as a UTF-8 CSV file.

    The source archive is Latin-1; we standardise on UTF-8 on the way out so
    that every later step can read the files without worrying about encoding.

    Args:
        splits: Dict of split name to DataFrame.
        splits_dir: Directory to write into; created if absent.
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        destination = splits_dir / f"{name}.csv"
        frame.to_csv(destination, index=False, encoding="utf-8")


def load_split(name: str, splits_dir: Path = SPLITS_DIR) -> pd.DataFrame:
    """Read one committed split back from disk. Used by every later step.

    Args:
        name: One of "train", "validation", "test".
        splits_dir: Directory holding the CSV files.

    Returns:
        DataFrame with "sentence", "label", "label_id" columns.

    Raises:
        ValueError: If `name` is not a known split name.
        FileNotFoundError: If the split has not been generated yet.
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}. Expected one of: {SPLIT_NAMES}")

    path = splits_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Generate the splits with: python -m data.split"
        )
    return pd.read_csv(path, encoding="utf-8")


def main() -> None:
    """CLI entry point: build, verify, save and report the splits."""
    parser = argparse.ArgumentParser(
        description="Create committed stratified train/validation/test splits.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"Annotator-agreement config to split (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for the split (default: {DEFAULT_SEED}).",
    )
    args = parser.parse_args()

    frame, report = load_phrasebank(args.config)
    print(f"Config: {args.config}   Seed: {args.seed}")
    print()
    print("Deduplication")
    print("-" * 68)
    print(report.summary())
    print()

    splits = stratified_split(frame, seed=args.seed)
    assert_no_overlap(splits)
    save_splits(splits)

    print("Split sizes")
    print("-" * 68)
    total = sum(len(f) for f in splits.values())
    for name in SPLIT_NAMES:
        size = len(splits[name])
        print(f"{name:<12} {size:>5}  ({100 * size / total:>4.1f}%)")
    print(f"{'total':<12} {total:>5}")
    print()

    print("Class distribution per split (count / percent)")
    print("-" * 68)
    header = f"{'label':<10}" + "".join(f"{name:>20}" for name in SPLIT_NAMES)
    print(header)
    distributions = {name: class_distribution(splits[name]) for name in SPLIT_NAMES}
    for label in LABEL_NAMES:
        cells = ""
        for name in SPLIT_NAMES:
            row = distributions[name].loc[label]
            cells += f"{int(row['count']):>13} / {row['percent']:>4.1f}%"
        print(f"{label:<10}{cells}")
    print()
    print(
        "Neutral is ~60% of the data. A model that blindly predicted 'neutral'\n"
        "for every sentence would score ~60% accuracy while being useless, and\n"
        "would get an F1 of 0 on both other classes. That is why the headline\n"
        "metric for this project is macro F1 - the unweighted mean of the three\n"
        "per-class F1 scores - which gives the 12% negative class exactly as much\n"
        "say as the 60% neutral one, and so cannot be gamed by ignoring it."
    )
    print()
    print(f"Wrote splits to {SPLITS_DIR}")
    print("Reminder: the test split is not to be touched until the final step.")


if __name__ == "__main__":
    main()
