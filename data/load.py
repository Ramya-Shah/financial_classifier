"""Load the Financial PhraseBank dataset and remove duplicate sentences.

Financial PhraseBank (Malo et al., 2014) is ~4,800 sentences taken from English
financial news, each hand-labelled by 5-8 annotators as negative, neutral or
positive. The annotators did not always agree, so the dataset ships four
versions ("configs") filtered by how much of the panel agreed on the label:

    sentences_50agree   ~4,846 sentences   >=50% of annotators agreed
    sentences_66agree   ~4,217 sentences   >=66% agreed   <-- what we use
    sentences_75agree   ~3,453 sentences   >=75% agreed
    sentences_allagree  ~2,264 sentences   100% agreed

This is a straight data/label-quality tradeoff: a higher agreement threshold
means cleaner labels, because the sentences that survive are the ones humans
found unambiguous, but it also means fewer training examples. We take
`sentences_66agree` as the middle setting: it drops the sentences where a bare
majority of annotators disagreed (those are mostly genuinely ambiguous, and a
model cannot learn a label that humans could not agree on) while keeping nearly
twice as much data as the all-agree config.

Why we read the original archive instead of `datasets.load_dataset()`
--------------------------------------------------------------------
SPEC.md asks for `financial_phrasebank` from Hugging Face. The canonical Hub
repo `takala/financial_phrasebank` distributes the data as a loading *script*
(`financial_phrasebank.py`) plus the author's original zip archive. Version 4
of the `datasets` library removed support for running dataset loading scripts,
so `load_dataset("financial_phrasebank", ...)` now raises
`RuntimeError: Dataset scripts are no longer supported`.

So we download the same zip archive from the same Hub repo and parse it here.
This is the authoritative source file, and doing the parsing in the open is
arguably better for a project meant to be read: the file format is four lines
of code, and nothing about where the labels came from is hidden.

The archive's text files use one line per example, in the format:

    Some sentence about a company .@neutral

They are encoded in Latin-1, not UTF-8, which is why decoding needs to say so
explicitly - a few sentences contain accented characters that raise
`UnicodeDecodeError` if you assume UTF-8.
"""

from __future__ import annotations

import argparse
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

# --- Where the data comes from -------------------------------------------------

HF_REPO_ID = "takala/financial_phrasebank"
HF_ARCHIVE_PATH = "data/FinancialPhraseBank-v1.0.zip"

# The archive's text files are Latin-1 (ISO-8859-1), not UTF-8.
ARCHIVE_ENCODING = "latin-1"

# Separator between the sentence and its label on each line.
LABEL_SEPARATOR = "@"

# Config name -> path of the corresponding text file inside the zip archive.
CONFIG_FILES: dict[str, str] = {
    "sentences_50agree": "FinancialPhraseBank-v1.0/Sentences_50Agree.txt",
    "sentences_66agree": "FinancialPhraseBank-v1.0/Sentences_66Agree.txt",
    "sentences_75agree": "FinancialPhraseBank-v1.0/Sentences_75Agree.txt",
    "sentences_allagree": "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
}

DEFAULT_CONFIG = "sentences_66agree"

# --- Label encoding ------------------------------------------------------------

# Fixed order, so that label id 0/1/2 means the same thing in every model, every
# confusion matrix and every saved checkpoint in this project. This matches the
# ordering the Hugging Face loading script used, so our numbers stay comparable
# to published results on this dataset.
LABEL_NAMES: tuple[str, ...] = ("negative", "neutral", "positive")
LABEL_TO_ID: dict[str, int] = {name: index for index, name in enumerate(LABEL_NAMES)}


# --- Duplicate reporting -------------------------------------------------------


@dataclass(frozen=True)
class DeduplicationReport:
    """Counts describing what `deduplicate` removed, so it can be reported."""

    n_rows_raw: int
    """Rows read from the archive, before any removal."""

    n_duplicate_rows_removed: int
    """Repeated sentences that agreed on their label; all but one copy dropped."""

    n_conflicting_sentences: int
    """Distinct sentences that appeared with two or more *different* labels."""

    n_conflicting_rows_removed: int
    """Rows dropped because they belonged to a conflicting sentence."""

    n_rows_final: int
    """Rows remaining, i.e. the number of unique usable sentences."""

    def summary(self) -> str:
        """Return a short human-readable summary of the deduplication."""
        return (
            f"Rows read from archive          : {self.n_rows_raw}\n"
            f"Duplicate rows removed          : {self.n_duplicate_rows_removed}\n"
            f"Conflicting sentences           : {self.n_conflicting_sentences} "
            f"({self.n_conflicting_rows_removed} rows removed)\n"
            f"Unique sentences remaining      : {self.n_rows_final}"
        )


# --- Loading -------------------------------------------------------------------


def download_archive() -> Path:
    """Download the Financial PhraseBank zip archive from the Hugging Face Hub.

    The file is cached under the standard Hugging Face cache directory, so this
    only hits the network the first time.

    Returns:
        Path to the downloaded zip archive on local disk.
    """
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_ARCHIVE_PATH,
        # This Hub repo is a *dataset* repo, not a model repo; without this the
        # Hub would look for a model of the same name and 404.
        repo_type="dataset",
    )
    return Path(local_path)


def read_config(config: str = DEFAULT_CONFIG) -> pd.DataFrame:
    """Read one agreement-level config out of the archive into a DataFrame.

    Args:
        config: One of the keys of `CONFIG_FILES`, e.g. "sentences_66agree".

    Returns:
        DataFrame with one row per line in the source file and columns:
            sentence  (str) the raw sentence text, unmodified
            label     (str) "negative" / "neutral" / "positive"
            label_id  (int) the same label as 0 / 1 / 2, per `LABEL_NAMES`

    Raises:
        KeyError: If `config` is not a known config name.
    """
    if config not in CONFIG_FILES:
        raise KeyError(
            f"Unknown config {config!r}. Expected one of: {sorted(CONFIG_FILES)}"
        )

    archive_path = download_archive()
    with zipfile.ZipFile(archive_path) as archive:
        raw_bytes = archive.read(CONFIG_FILES[config])

    text = raw_bytes.decode(ARCHIVE_ENCODING)

    records: list[tuple[str, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue  # Skip blank lines, including a trailing newline at EOF.

        # Split on the *last* separator. Splitting on the first would corrupt any
        # sentence that itself contains an "@" (an email address, say).
        sentence, _, label = line.rpartition(LABEL_SEPARATOR)
        if not sentence or label not in LABEL_TO_ID:
            raise ValueError(
                f"Malformed line {line_number} in {config}: {line!r}. "
                f"Expected 'sentence{LABEL_SEPARATOR}label'."
            )
        records.append((sentence, label))

    frame = pd.DataFrame(records, columns=["sentence", "label"])
    frame["label_id"] = frame["label"].map(LABEL_TO_ID)
    return frame


# --- Deduplication -------------------------------------------------------------


def _duplicate_key(sentences: pd.Series) -> pd.Series:
    """Normalise sentences into a key used only for duplicate detection.

    Two sentences that differ solely in capitalisation or in runs of whitespace
    are the same sentence for our purposes: if one landed in train and the other
    in test, the model would effectively be tested on something it had memorised.
    So the key lowercases and collapses whitespace.

    This is only ever used for *grouping*. The `sentence` column keeps the
    original text, because that is what the models should actually see.

    Args:
        sentences: Series of raw sentence strings.

    Returns:
        Series of normalised keys, aligned with the input index.
    """
    return (
        sentences.str.strip()
        .str.lower()
        # \s+ -> single space, so "word  word" and "word word" collapse together.
        .str.replace(r"\s+", " ", regex=True)
    )


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, DeduplicationReport]:
    """Remove repeated sentences, before any train/validation/test splitting.

    This has to happen *before* splitting, not after. If the same sentence
    appears in both the training set and the test set, the model has already
    seen the answer, and every score in the project is quietly inflated. That is
    label leakage, and it is invisible in the metrics - the numbers just look
    better than the model deserves.

    Two distinct cases are handled:

    1. The same sentence appears more than once with the *same* label. Harmless
       to the label, so we simply keep the first copy.
    2. The same sentence appears with *different* labels. There is no correct
       answer to keep here: the annotators contradicted each other, so the
       example is unlearnable and would also make evaluation meaningless. We
       drop every copy. (This does not occur in `sentences_66agree`, but it does
       occur in the lower-agreement configs, so the code handles it rather than
       assuming it away.)

    Args:
        frame: DataFrame as returned by `read_config`.

    Returns:
        Tuple of (deduplicated DataFrame with the original index reset, report).
    """
    working = frame.copy()
    working["_key"] = _duplicate_key(working["sentence"])
    n_rows_raw = len(working)

    # Case 2: find keys whose rows do not all carry the same label.
    labels_per_key = working.groupby("_key")["label"].nunique()
    conflicting_keys = set(labels_per_key[labels_per_key > 1].index)

    is_conflicting = working["_key"].isin(conflicting_keys)
    n_conflicting_rows = int(is_conflicting.sum())
    working = working[~is_conflicting]

    # Case 1: of the remaining rows, keep one per key.
    n_rows_before_dropping_duplicates = len(working)
    working = working.drop_duplicates(subset="_key", keep="first")
    n_duplicate_rows = n_rows_before_dropping_duplicates - len(working)

    working = working.drop(columns="_key").reset_index(drop=True)

    report = DeduplicationReport(
        n_rows_raw=n_rows_raw,
        n_duplicate_rows_removed=n_duplicate_rows,
        n_conflicting_sentences=len(conflicting_keys),
        n_conflicting_rows_removed=n_conflicting_rows,
        n_rows_final=len(working),
    )
    return working, report


def load_phrasebank(
    config: str = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, DeduplicationReport]:
    """Read a config and deduplicate it. This is the function other code calls.

    Args:
        config: Agreement-level config name, e.g. "sentences_66agree".

    Returns:
        Tuple of (deduplicated DataFrame, deduplication report).
    """
    return deduplicate(read_config(config))


# --- Reporting -----------------------------------------------------------------


def class_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise how many sentences carry each label.

    Args:
        frame: DataFrame with a "label" column.

    Returns:
        DataFrame indexed by label name (in `LABEL_NAMES` order) with columns
        "count" and "percent".
    """
    counts = frame["label"].value_counts().reindex(LABEL_NAMES, fill_value=0)
    return pd.DataFrame(
        {
            "count": counts,
            "percent": (100 * counts / len(frame)).round(1),
        }
    )


def main() -> None:
    """CLI entry point: load the dataset and print what we got."""
    parser = argparse.ArgumentParser(
        description="Load Financial PhraseBank and report duplicates and classes.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        choices=sorted(CONFIG_FILES),
        help=f"Annotator-agreement config to load (default: {DEFAULT_CONFIG}).",
    )
    args = parser.parse_args()

    frame, report = load_phrasebank(args.config)

    print(f"Config: {args.config}")
    print()
    print("Deduplication")
    print("-" * 60)
    print(report.summary())
    print()
    print("Class distribution")
    print("-" * 60)
    print(class_distribution(frame).to_string())
    print()
    print("Example rows")
    print("-" * 60)
    for _, row in frame.head(3).iterrows():
        print(f"[{row['label']}] {row['sentence'][:100]}")


if __name__ == "__main__":
    main()
