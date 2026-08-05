"""Fine-tune DistilBERT for 3-class financial sentiment, with an explicit loop.

No Hugging Face `Trainer`. The training loop is written out below because it is
about twenty lines and it is where the concepts actually live: forward pass,
loss, `backward()`, optimiser step, scheduler step, zeroing gradients.

Run it with:

    python -m models.distilbert --mode train
    python -m models.distilbert --mode predict --text "Operating profit fell to EUR 1.2mn"

What fine-tuning actually changes
---------------------------------
`distilbert-base-uncased` arrives already trained on a very large amount of
generic English (BookCorpus and Wikipedia), by masked language modelling: hide a
word, predict it from both sides of its context. To do that well the model has
to build up a great deal of transferable knowledge - syntax, word senses,
negation, the fact that "rose" and "climbed" behave alike near numbers. Those
66 million weights already encode most of what is needed to read a sentence.

Fine-tuning keeps all of that and nudges it. Concretely:

  * The **pretrained head is thrown away.** The masked-language-modelling head
    projects onto the 30,522-token vocabulary - it answers "which word is
    missing?", which is not our question. `AutoModelForSequenceClassification`
    discards it and attaches a fresh, randomly initialised 3-way classifier on
    top of the [CLS] position instead. Loading the checkpoint prints exactly
    this: `vocab_projector`/`vocab_transform` reported UNEXPECTED (present in
    the checkpoint, dropped), and `pre_classifier`/`classifier` reported MISSING
    (newly created, random).

  * **Every other weight keeps training**, at a very small learning rate. This
    is the difference from Step 3, where the encoder was frozen and only a small
    head learned on top of fixed vectors. Here the gradient flows all the way
    back through all six transformer layers, so the representations themselves
    reshape around financial language.

Why ~3,000 examples is enough
-----------------------------
Training a transformer from scratch needs millions of examples because it starts
from random noise and has to learn English itself - what a word is, how word
order works, what negation does - before it can learn sentiment. Fine-tuning
starts from a model that already knows all of that. The only thing genuinely
new is the mapping from "meaning of this sentence" to one of three labels, and
that mapping is simple. So the data requirement collapses by three orders of
magnitude: we are re-aiming an existing capability, not building one.

The flip side is that the pretrained knowledge can be *damaged* by training too
hard, which is why the learning rate is 2e-5 rather than the 1e-3 that would be
ordinary for a small network trained from scratch. See `LEARNING_RATE` below.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from data.load import LABEL_NAMES
from data.split import load_split
from models.mlp_numpy import macro_f1

# --- Configuration -------------------------------------------------------------

MODEL_NAME = "distilbert-base-uncased"
N_CLASSES = len(LABEL_NAMES)

# Where the fine-tuned weights are written. Gitignored: ~250 MB, regenerable.
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints" / "distilbert"

# Hyperparameters. These are the standard BERT fine-tuning recipe from the
# original paper's appendix, and they are standard because they work across a
# wide range of tasks - not something worth searching over here.

# 2e-5 is roughly fifty times smaller than a typical from-scratch learning rate.
# The reason is the whole point of fine-tuning: the pretrained weights are
# already close to a good solution, and large steps would destroy the knowledge
# we are paying for. Training a pretrained model too aggressively causes
# "catastrophic forgetting" - the weights are dragged so far that the general
# language understanding is overwritten before the task is learned, and the
# result underperforms even the frozen-embedding model of Step 3.
LEARNING_RATE = 2e-5

BATCH_SIZE = 16
N_EPOCHS = 4

# Fraction of total training steps spent linearly ramping the learning rate up
# from 0 before it linearly decays back to 0. The classifier head starts random,
# so the first few batches produce large, badly-aimed gradients; taking full-size
# steps on those would disturb the pretrained encoder for no good reason. Warmup
# lets the head find its feet while the encoder is barely touched.
WARMUP_RATIO = 0.1

# Sentences are short - mean 31 tokens, 99th percentile 67 - so this cap
# truncates 0.03% of the training set. Batches are padded dynamically to their
# own longest member rather than to this length; see `collate`.
MAX_LENGTH = 128

DEFAULT_SEED = 42


# --- Reproducibility -----------------------------------------------------------


def set_seeds(seed: int = DEFAULT_SEED) -> None:
    """Seed every random number generator that affects training.

    Four separate sources of randomness matter here: Python's `random` (used by
    some tokenizer internals), numpy, torch on CPU, and torch on CUDA. Seeding
    only torch is a common half-measure that leaves the DataLoader's shuffling
    unseeded.

    An honest caveat, worth stating rather than hiding: **this does not make
    fine-tuning results identical across machines**, and even on one machine the
    spread across *different* seeds is real. Fine-tuning a pretrained model on a
    few thousand examples is well known to vary by one to two points of macro F1
    between seeds, because the classifier head starts from random values and
    only four epochs is not long enough to wash that out. A single fine-tuning
    number should be read as one sample, not as a precise measurement. Reporting
    a mean and range over several seeds would be the rigorous thing to do.

    Args:
        seed: The seed to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA if available, else CPU.

    Returns:
        The torch device to place the model and batches on.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Data ----------------------------------------------------------------------


class SentenceDataset(Dataset):
    """Wraps a split's sentences and labels for use with a torch DataLoader.

    Deliberately stores raw strings and tokenises later, in `collate`, rather
        than tokenising everything up front. That is what makes dynamic padding
    possible - see `make_collate_fn`.
    """

    def __init__(self, sentences: list[str], labels: list[int]) -> None:
        """Args:
        sentences: Raw sentence strings.
        labels: Integer class ids, same length as `sentences`.
        """
        self.sentences = sentences
        self.labels = labels

    def __len__(self) -> int:
        """Number of examples."""
        return len(self.sentences)

    def __getitem__(self, index: int) -> tuple[str, int]:
        """Return the (sentence, label) pair at `index`."""
        return self.sentences[index], self.labels[index]


def make_collate_fn(tokenizer):
    """Build the function that turns a list of examples into a padded batch.

    Tokenisation, padding, truncation and attention masks all happen here.

    **Tokenisation** splits text into subword pieces from a fixed 30,522-entry
    vocabulary and maps each to an integer id. Subwords rather than whole words
    means there is no such thing as an unknown word: "Technopolis" that the
    vocabulary has never seen simply becomes several known pieces.

    **Padding** exists because a tensor has to be rectangular, but sentences
    have different lengths. Short sequences are filled with a special [PAD]
    token so every row in the batch is the same width.

    **The attention mask** is the fix for the problem padding creates. It is a
    0/1 tensor the same shape as the input ids: 1 for a real token, 0 for
    padding. Self-attention lets every position look at every other position, so
    without the mask the model would attend to the [PAD] tokens and their
    (meaningless) embeddings would contaminate the representation of the real
    words - and a sentence's prediction would change depending on what else
    happened to be in its batch. The mask is applied inside attention by adding
    a large negative number to the scores of masked positions before the softmax,
    which drives their attention weight to effectively zero.

    **Dynamic padding**: `padding=True` pads to the longest sequence *in this
    batch*, not to `MAX_LENGTH`. Since the mean sentence is 31 tokens and the cap
    is 128, padding everything to 128 would mean roughly three quarters of the
    computation was spent on padding. Truncation still applies at `MAX_LENGTH`
    for the rare very long sentence.

    Args:
        tokenizer: A Hugging Face tokenizer.

    Returns:
        A collate function suitable for `DataLoader(collate_fn=...)`.
    """

    def collate(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        sentences = [sentence for sentence, _ in batch]
        labels = [label for _, label in batch]

        encoded = tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        # The model computes the loss internally when given a "labels" entry.
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    return collate


def build_dataloaders(
    tokenizer, batch_size: int = BATCH_SIZE
) -> tuple[DataLoader, DataLoader]:
    """Build the training and validation DataLoaders.

    The test split is deliberately not loaded here.

    Args:
        tokenizer: A Hugging Face tokenizer.
        batch_size: Examples per batch.

    Returns:
        Tuple of (train loader, validation loader).
    """
    collate = make_collate_fn(tokenizer)

    train_frame = load_split("train")
    validation_frame = load_split("validation")

    train_loader = DataLoader(
        SentenceDataset(
            train_frame["sentence"].tolist(), train_frame["label_id"].tolist()
        ),
        batch_size=batch_size,
        # Reshuffle every epoch so batch composition changes between passes.
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        SentenceDataset(
            validation_frame["sentence"].tolist(),
            validation_frame["label_id"].tolist(),
        ),
        batch_size=batch_size,
        # No shuffling for evaluation: it changes nothing and makes the order of
        # returned predictions unpredictable.
        shuffle=False,
        collate_fn=collate,
    )
    return train_loader, validation_loader


# --- Model ---------------------------------------------------------------------


def build_model() -> torch.nn.Module:
    """Load pretrained DistilBERT with a fresh 3-class classification head.

    Returns:
        The model, on CPU. Caller is responsible for `.to(device)`.
    """
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=N_CLASSES,
        # Stored in the checkpoint config, so a loaded model knows that class 0
        # means "negative" without the caller having to remember.
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
    )


# --- Evaluation ----------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float | np.ndarray]:
    """Run the model over a loader and score it.

    `@torch.no_grad()` disables gradient tracking for everything inside. During
    evaluation there is no backward pass, so building the computation graph would
    waste both time and a lot of memory.

    Args:
        model: The model to evaluate.
        loader: DataLoader over the split to score.
        device: Device the model lives on.

    Returns:
        Dict with "loss", "macro_f1", "accuracy", and the raw "predictions" and
        "labels" arrays.
    """
    # eval() switches dropout off. DistilBERT applies dropout during training as
    # regularisation; leaving it on at evaluation would make predictions random
    # and scores needlessly worse.
    model.eval()

    total_loss = 0.0
    n_batches = 0
    all_predictions: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)

        total_loss += outputs.loss.item()
        n_batches += 1
        all_predictions.append(outputs.logits.argmax(dim=-1).cpu().numpy())
        all_labels.append(batch["labels"].cpu().numpy())

    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)

    return {
        "loss": total_loss / max(n_batches, 1),
        "macro_f1": macro_f1(labels, predictions),
        "accuracy": float((predictions == labels).mean()),
        "predictions": predictions,
        "labels": labels,
    }


# --- Training ------------------------------------------------------------------


@dataclass
class FineTuneHistory:
    """Per-epoch metrics from fine-tuning."""

    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    validation_macro_f1: list[float] = field(default_factory=list)
    validation_accuracy: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_macro_f1: float = 0.0


def train_model(
    epochs: int = N_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    warmup_ratio: float = WARMUP_RATIO,
    seed: int = DEFAULT_SEED,
    checkpoint_dir: Path = CHECKPOINT_DIR,
) -> FineTuneHistory:
    """Fine-tune DistilBERT, keeping the best checkpoint by validation macro F1.

    Args:
        epochs: Number of passes over the training set.
        batch_size: Examples per batch.
        learning_rate: Peak learning rate, reached at the end of warmup.
        warmup_ratio: Fraction of total steps spent warming up.
        seed: Seed for all random number generators.
        checkpoint_dir: Directory the best model and tokenizer are saved to.

    Returns:
        A `FineTuneHistory` of per-epoch metrics.
    """
    set_seeds(seed)
    device = get_device()
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader, validation_loader = build_dataloaders(tokenizer, batch_size)

    model = build_model().to(device)

    # AdamW = Adam with *decoupled* weight decay. Plain Adam applies L2
    # regularisation by adding it to the gradient, where it then gets divided by
    # Adam's per-parameter adaptive scaling - so parameters with large gradient
    # history end up barely regularised at all. AdamW applies the decay directly
    # to the weights instead, sidestepping the interaction. It is the standard
    # choice for transformers for exactly this reason.
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimiser,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    print(
        f"{len(train_loader)} batches/epoch x {epochs} epochs = {total_steps} steps "
        f"({int(warmup_ratio * total_steps)} warmup)"
    )
    print()

    history = FineTuneHistory()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        # train() re-enables dropout, which evaluate() turned off last epoch.
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}

            # --- the five lines that are the whole of training ---------------
            outputs = model(**batch)          # 1. forward; loss computed inside
            loss = outputs.loss               #    because "labels" was passed
            loss.backward()                   # 2. backprop: fills every .grad
            optimiser.step()                  # 3. update weights using .grad
            scheduler.step()                  # 4. advance the learning rate
            optimiser.zero_grad()             # 5. reset .grad to zero
            # -----------------------------------------------------------------
            #
            # Step 5 is the one that surprises people. PyTorch *accumulates* into
            # `.grad` rather than overwriting it - deliberately, so that a large
            # batch can be split across several forward passes. The cost is that
            # forgetting to zero silently sums this batch's gradient onto the
            # last one, and training quietly degrades with no error. Step 3's
            # numpy loop needed no equivalent, because `backward()` there
            # returned fresh arrays instead of accumulating into stored ones.

            # .item() pulls the scalar out and detaches it from the computation
            # graph. Accumulating the *tensor* instead would keep every batch's
            # graph alive for the whole epoch and exhaust memory.
            running_loss += loss.item()
            if step % 50 == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)}  "
                    f"loss {running_loss / step:.4f}  "
                    f"lr {scheduler.get_last_lr()[0]:.2e}",
                    # Without this, Python buffers stdout whenever it is
                    # redirected to a file rather than a terminal, and a
                    # 20-minute run appears to print nothing until it finishes.
                    flush=True,
                )

        scores = evaluate(model, validation_loader, device)
        history.train_loss.append(running_loss / len(train_loader))
        history.validation_loss.append(float(scores["loss"]))
        history.validation_macro_f1.append(float(scores["macro_f1"]))
        history.validation_accuracy.append(float(scores["accuracy"]))

        print(
            f"epoch {epoch}  train loss {history.train_loss[-1]:.4f}  "
            f"val loss {history.validation_loss[-1]:.4f}  "
            f"val macro F1 {history.validation_macro_f1[-1]:.4f}  "
            f"val acc {history.validation_accuracy[-1]:.4f}"
        )

        # Keep the best epoch by validation macro F1, not the last one. Four
        # epochs is enough to start overfitting a dataset this small, so the
        # final epoch is not reliably the best one - and macro F1 is the metric
        # the project is judged on, so it is the metric selection uses.
        if history.validation_macro_f1[-1] > history.best_macro_f1:
            history.best_macro_f1 = history.validation_macro_f1[-1]
            history.best_epoch = epoch
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            print(f"  -> new best, saved to {checkpoint_dir}")
        print()

    # Record how the run went alongside the weights, so a loaded checkpoint can
    # be traced back to the run that produced it.
    (checkpoint_dir / "history.json").write_text(
        json.dumps(asdict(history), indent=2), encoding="utf-8"
    )

    print(
        f"Best: epoch {history.best_epoch}, "
        f"validation macro F1 {history.best_macro_f1:.4f}"
    )
    return history


# --- Loading and prediction ----------------------------------------------------


def load_finetuned(checkpoint_dir: Path = CHECKPOINT_DIR):
    """Load the fine-tuned model and tokenizer from disk.

    This is what makes the repo work standalone: Step 5's evaluation and Step 6's
    API load the saved weights rather than retraining.

    Args:
        checkpoint_dir: Directory written by `train_model`.

    Returns:
        Tuple of (model in eval mode on the best available device, tokenizer,
        device).

    Raises:
        FileNotFoundError: If no checkpoint has been saved yet.
    """
    if not (checkpoint_dir / "config.json").exists():
        raise FileNotFoundError(
            f"No fine-tuned model at {checkpoint_dir}. Train one with: "
            f"python -m models.distilbert --mode train"
        )

    device = get_device()
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    return model, tokenizer, device


@torch.no_grad()
def predict(
    texts: list[str],
    model=None,
    tokenizer=None,
    device: torch.device | None = None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Predict class probabilities for raw sentences.

    Args:
        texts: Sentences to classify.
        model: A loaded model; loaded from the checkpoint if omitted.
        tokenizer: A matching tokenizer; loaded from the checkpoint if omitted.
        device: Device to run on; inferred if omitted.
        batch_size: Sentences per forward pass.

    Returns:
        Array of shape (len(texts), 3) of probabilities, rows summing to 1,
        with columns ordered as `LABEL_NAMES`.
    """
    if model is None or tokenizer is None:
        model, tokenizer, device = load_finetuned()
    if device is None:
        device = get_device()

    all_probabilities: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        logits = model(**encoded).logits
        # softmax over the class dimension turns logits into probabilities.
        all_probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())

    return np.concatenate(all_probabilities)


def main() -> None:
    """CLI entry point: train the model, or load it and classify a sentence."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT, or predict with the fine-tuned model.",
    )
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--text",
        default="Operating profit fell to EUR 1.2 mn from EUR 2.7 mn a year earlier.",
        help="Sentence to classify in --mode predict.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        print("Reminder: the test split has still not been touched.")
        return

    probabilities = predict([args.text])[0]
    ranked = sorted(zip(LABEL_NAMES, probabilities), key=lambda p: -p[1])
    print(f"{args.text!r}")
    print(f"  -> {ranked[0][0]} ({ranked[0][1]:.3f})")
    for name, probability in ranked:
        print(f"     {name:<9} {probability:.4f}")


if __name__ == "__main__":
    main()
