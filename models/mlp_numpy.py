"""A two-layer neural network written from scratch in numpy, backprop by hand.

No autograd. Every derivative below is derived on paper and implemented
explicitly, and `tests/test_gradients.py` proves the implementation matches the
finite-difference gradient to ~1e-9.

Run it with:

    python -m models.mlp_numpy

Architecture
------------
    384 (frozen sentence embedding)  ->  128 (ReLU)  ->  3 (softmax)

The network never sees text. Step 2's model worked on raw word counts; here each
sentence is first turned into a single 384-dimensional vector by a pretrained
sentence encoder (`all-MiniLM-L6-v2`), and the network learns on those vectors.

Those embeddings are **frozen**: the encoder runs once, its output is cached to
disk, and it is never updated. So this step is not "a transformer versus TF-IDF"
- it is asking a narrower question: how much does a *better input
representation* buy, holding the classifier simple? TF-IDF says two sentences
are similar if they share literal words. The embedding says they are similar if
they mean similar things, so "profit rose" and "earnings climbed" land near each
other despite sharing no vocabulary. That is the gain being measured. Step 4
unfreezes the encoder, which is the other half of the story.

Notation used throughout
------------------------
    N  batch size          X   (N, 384)  input embeddings
    D  input dim,   384    Z1  (N, 128)  hidden pre-activations
    H  hidden dim,  128    A1  (N, 128)  hidden activations, after ReLU
    C  classes,     3      Z2  (N, 3)    output logits ("logit" = raw score
                                          before softmax, any real number)

    W1 (D, H)  b1 (H,)     W2 (H, C)  b2 (C,)

Forward pass:

    Z1 = X  @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    loss = mean over the batch of cross_entropy(softmax(Z2), y)

Gradients are named `dW1` for dL/dW1 and so on. Every one is written in terms
of the *chain rule*: to get the derivative of the loss with respect to something
early in the network, multiply the derivatives of each step between it and the
loss. Backprop is exactly that, computed right-to-left so shared sub-results are
reused instead of recomputed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.load import LABEL_NAMES
from data.split import SPLIT_NAMES, load_split

# --- Configuration -------------------------------------------------------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
HIDDEN_DIM = 128
N_CLASSES = len(LABEL_NAMES)

# Cached embeddings live here. Gitignored (*.npy): they are large and fully
# regenerable from the committed splits.
EMBEDDINGS_DIR = Path(__file__).parent.parent / "data" / "embeddings"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

DEFAULT_SEED = 42


# --- Embeddings ----------------------------------------------------------------


def embed_split(name: str, batch_size: int = 64) -> np.ndarray:
    """Return the embedding matrix for one split, computing it once and caching.

    The sentence encoder is by far the slowest part of this step, and it is
    completely deterministic - the same sentence always produces the same vector,
    because the encoder is frozen and runs in inference mode. So it is wasteful
    to recompute it on every training run. We encode once, save an `.npy`, and
    load from disk thereafter.

    Args:
        name: Split name, one of "train", "validation", "test".
        batch_size: Sentences encoded per forward pass through the encoder.

    Returns:
        Array of shape (n_sentences, 384), float32, rows aligned with the split's
        CSV row order.
    """
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = EMBEDDINGS_DIR / f"{name}.npy"

    if cache_path.exists():
        return np.load(cache_path)

    # Imported lazily: this pulls in torch, which is slow to import and is not
    # needed at all once the cache exists.
    from sentence_transformers import SentenceTransformer

    frame = load_split(name)
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = encoder.encode(
        frame["sentence"].tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        # Scale every vector to unit length. This puts all inputs on the same
        # scale, which keeps the gradient magnitudes reaching W1 in a sane range
        # and means one unusually long sentence cannot dominate a batch.
        normalize_embeddings=True,
    ).astype(np.float32)

    np.save(cache_path, embeddings)
    return embeddings


# --- Activation and loss primitives --------------------------------------------


def relu(z: np.ndarray) -> np.ndarray:
    """ReLU activation: max(0, z), applied elementwise.

    This is what makes the network non-linear. Without it, two stacked linear
    layers would collapse algebraically into a single linear layer
    (X @ W1 @ W2 is just X @ some_matrix), and the whole thing would be no more
    expressive than logistic regression.
    """
    return np.maximum(0.0, z)


def relu_gradient(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU with respect to its input: 1 where z > 0, else 0.

    ReLU is not differentiable exactly at z = 0 (the left and right slopes
    disagree). By convention the subgradient 0 is used there. It makes no
    practical difference: hitting exactly 0.0 in floating point is vanishingly
    rare, and the loss is unaffected either way.
    """
    return (z > 0).astype(z.dtype)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log(softmax(logits)), row-wise. The log-sum-exp trick.

    Why the naive version breaks
    ----------------------------
    Softmax is  p_i = exp(z_i) / sum_j exp(z_j),  and cross-entropy then takes
    its log. Computing that literally has two failure modes, both of which
    produce `nan` and destroy the run:

      * **Overflow.** float32 tops out around 3.4e38, and exp(z) passes that at
        about z = 89. Logits are unbounded and grow as the network gets
        confident, so exp(z) becomes `inf`, and inf / inf = `nan`.
      * **Underflow.** For very negative z, exp(z) rounds to exactly 0.0, and
        log(0) = -inf.

    The fix
    -------
    Softmax is invariant to shifting every logit in a row by the same constant:

        exp(z_i - m) / sum_j exp(z_j - m)
          = [exp(z_i) / exp(m)] / [sum_j exp(z_j) / exp(m)]
          = exp(z_i) / sum_j exp(z_j)

    the exp(m) cancels top and bottom. So choose m = max(z) for the row. Then
    every (z_i - m) <= 0, so every exp() is in (0, 1] and can never overflow.
    And the largest term is exp(0) = 1, so the sum is at least 1, which means
    log(sum) is always finite - underflow is impossible too.

    Writing it in log space,

        log_softmax(z_i) = (z_i - m) - log(sum_j exp(z_j - m))

    which never calls log() on a value that could be zero. Cross-entropy needs
    the log anyway, so going through log space costs nothing and removes both
    failure modes.

    Args:
        logits: Array of shape (N, C), raw scores.

    Returns:
        Array of shape (N, C) of log-probabilities; exp() of each row sums to 1.
    """
    # keepdims so the (N, 1) maximum broadcasts back across the C columns.
    row_max = logits.max(axis=1, keepdims=True)
    shifted = logits - row_max
    log_sum_exp = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return shifted - log_sum_exp


def softmax(logits: np.ndarray) -> np.ndarray:
    """Stable row-wise softmax, turning logits into probabilities summing to 1.

    Obtained by exponentiating the stable log-softmax, so it inherits its
    numerical safety.

    Args:
        logits: Array of shape (N, C).

    Returns:
        Array of shape (N, C) of probabilities, each row summing to 1.
    """
    return np.exp(log_softmax(logits))


def cross_entropy_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy loss over a batch.

    Cross-entropy for one example is  -log(probability assigned to the true
    class). It is 0 when the model puts all its probability on the right answer
    and grows without bound as that probability approaches 0. Because only the
    true class's term survives (the one-hot target zeroes the rest), there is no
    need to build a one-hot matrix - just index the right column.

    Args:
        logits: Array of shape (N, C).
        labels: Integer array of shape (N,) with values in [0, C).

    Returns:
        Mean loss over the batch, as a Python float.
    """
    log_probabilities = log_softmax(logits)
    # Fancy indexing: for each row n, pick column labels[n].
    correct_class_log_probabilities = log_probabilities[
        np.arange(len(labels)), labels
    ]
    return float(-correct_class_log_probabilities.mean())


# --- The network ---------------------------------------------------------------


@dataclass
class ForwardCache:
    """Intermediate values from the forward pass, needed again during backprop.

    Backprop reuses quantities the forward pass already computed (the chain rule
    multiplies by them), so they are kept rather than recomputed. This is the
    memory-for-compute trade every deep learning framework makes, and it is why
    training a network needs far more memory than running one.
    """

    inputs: np.ndarray
    """X, shape (N, D)."""

    hidden_pre_activation: np.ndarray
    """Z1, shape (N, H). Needed for the ReLU derivative."""

    hidden_activation: np.ndarray
    """A1, shape (N, H). Needed for dW2."""

    logits: np.ndarray
    """Z2, shape (N, C)."""


class MLP:
    """A two-layer fully connected network: Linear -> ReLU -> Linear -> softmax.

    Attributes:
        W1, b1, W2, b2: The learned parameters.
    """

    def __init__(
        self,
        input_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
        output_dim: int = N_CLASSES,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """Initialise the parameters.

        Weights use **He initialisation**: normal noise scaled by
        sqrt(2 / fan_in), where fan_in is the number of inputs to the layer.

        The reasoning: if weights start too large the activations grow layer
        over layer until the loss explodes; too small and they shrink towards
        zero until no gradient reaches the early layers. Scaling by
        1/sqrt(fan_in) keeps the variance of a layer's output roughly equal to
        the variance of its input, because summing fan_in independent terms
        multiplies the variance by fan_in. The extra factor of 2 is specifically
        for ReLU: it zeroes out about half its inputs, halving the variance, so
        the 2 compensates.

        Biases start at zero. There is no symmetry problem in doing so - the
        random weights already break the symmetry between units, which is the
        thing that matters. (If *weights* were all zeroed, every hidden unit
        would receive an identical gradient forever and the network could never
        learn more than one distinct feature.)

        Args:
            input_dim: Size of each input vector.
            hidden_dim: Number of hidden units.
            output_dim: Number of classes.
            seed: Seed for reproducible initialisation.
        """
        rng = np.random.default_rng(seed)

        # float64 throughout. The gradient check needs the precision, and at
        # this size there is no speed reason to prefer float32.
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)

    @property
    def parameters(self) -> dict[str, np.ndarray]:
        """The learned arrays, keyed by name. Mutated in place by the optimiser."""
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, inputs: np.ndarray) -> tuple[np.ndarray, ForwardCache]:
        """Run the forward pass.

        Args:
            inputs: X, shape (N, D).

        Returns:
            Tuple of (logits of shape (N, C), cache for backprop).
        """
        # Layer 1: affine. b1 has shape (H,) and broadcasts across all N rows.
        hidden_pre_activation = inputs @ self.W1 + self.b1

        # Layer 1: non-linearity.
        hidden_activation = relu(hidden_pre_activation)

        # Layer 2: affine. No activation here - softmax is folded into the loss.
        logits = hidden_activation @ self.W2 + self.b2

        cache = ForwardCache(
            inputs=inputs,
            hidden_pre_activation=hidden_pre_activation,
            hidden_activation=hidden_activation,
            logits=logits,
        )
        return logits, cache

    def backward(
        self, cache: ForwardCache, labels: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Backpropagate the loss to every parameter. Derived by hand below.

        Args:
            cache: The `ForwardCache` from the matching `forward` call.
            labels: Integer labels of shape (N,).

        Returns:
            Dict with keys "W1", "b1", "W2", "b2", each the gradient of the mean
            batch loss with respect to that parameter, same shape as it.
        """
        batch_size = len(labels)

        # === Step 1: dL/dZ2 - softmax and cross-entropy together ==============
        #
        # Derived jointly, because the algebra collapses beautifully. With
        # p = softmax(Z2) and t the one-hot target, for a single example:
        #
        #     L = -sum_k t_k * log(p_k)
        #
        # Differentiating with respect to logit z_i, and using
        # dp_k/dz_i = p_k * (delta_ki - p_i)  (the softmax Jacobian):
        #
        #     dL/dz_i = -sum_k t_k * (1/p_k) * p_k * (delta_ki - p_i)
        #             = -sum_k t_k * (delta_ki - p_i)
        #             = -t_i + p_i * sum_k t_k
        #             = p_i - t_i           (since the one-hot t sums to 1)
        #
        # So the gradient is simply **predicted probability minus truth**. This
        # is why softmax is not applied in `forward`: computing it separately
        # would mean implementing that Jacobian explicitly, and would reintroduce
        # the division by p_k that the log-sum-exp form was designed to avoid.
        #
        # A useful consequence: the gradient is bounded in [-1, 1] and is near
        # zero exactly when the prediction is already correct and confident.
        probabilities = softmax(cache.logits)
        d_logits = probabilities.copy()
        # Subtract 1 from the true class's entry. Equivalent to (p - one_hot),
        # without materialising the one-hot matrix.
        d_logits[np.arange(batch_size), labels] -= 1.0
        # The loss is the *mean* over the batch, so every gradient carries the
        # 1/N. Dividing once here propagates it to all four parameters.
        d_logits /= batch_size

        # === Step 2: through the second affine layer, Z2 = A1 @ W2 + b2 =======
        #
        # For a matrix product, the derivative with respect to each factor is the
        # upstream gradient multiplied by the *other* factor, transposed. The
        # transposes are fixed by shape: dW2 must match W2's (H, C), and
        # A1.T (H, N) @ d_logits (N, C) is the only arrangement that gives it.
        d_W2 = cache.hidden_activation.T @ d_logits          # (H, C)

        # b2 is added identically to every row, so dZ2/db2 = 1 for each row and
        # the contributions from all N examples sum.
        d_b2 = d_logits.sum(axis=0)                          # (C,)

        # Chain rule back into the hidden activations.
        d_hidden_activation = d_logits @ self.W2.T           # (N, H)

        # === Step 3: back through the ReLU ====================================
        #
        # A1 = relu(Z1) is elementwise, so its Jacobian is diagonal and the chain
        # rule is an elementwise *multiply*, not a matrix product: the gradient
        # passes through untouched where Z1 > 0 and is blocked where Z1 <= 0.
        #
        # This is the "dying ReLU" mechanism: a unit whose pre-activation is
        # negative for every input receives zero gradient forever and can never
        # recover.
        d_hidden_pre_activation = d_hidden_activation * relu_gradient(
            cache.hidden_pre_activation
        )                                                     # (N, H)

        # === Step 4: through the first affine layer, Z1 = X @ W1 + b1 =========
        # Identical in form to step 2.
        d_W1 = cache.inputs.T @ d_hidden_pre_activation      # (D, H)
        d_b1 = d_hidden_pre_activation.sum(axis=0)           # (H,)

        # dL/dX is not computed: X is the frozen embedding, not a parameter, so
        # there is nothing further back to update. Step 4 is precisely where that
        # changes - fine-tuning means letting the gradient keep flowing into the
        # encoder that produced X.

        return {"W1": d_W1, "b1": d_b1, "W2": d_W2, "b2": d_b2}

    def predict_probabilities(self, inputs: np.ndarray) -> np.ndarray:
        """Class probabilities for each input row, shape (N, C)."""
        logits, _ = self.forward(inputs)
        return softmax(logits)

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Predicted class id for each input row, shape (N,)."""
        logits, _ = self.forward(inputs)
        # argmax of the logits equals argmax of the softmax, since softmax is
        # monotonic - so the exponentials can be skipped entirely here.
        return logits.argmax(axis=1)


# --- Optimiser -----------------------------------------------------------------


class SGDMomentum:
    """Mini-batch stochastic gradient descent, with optional momentum.

    Plain SGD takes a step straight downhill:  p <- p - lr * g.

    **Momentum** keeps a running velocity instead, an exponentially decaying
    average of past gradients:

        v <- mu * v - lr * g
        p <- p + v

    Two things this fixes. First, consistent directions accumulate: if the
    gradient keeps pointing the same way, v grows and the effective step becomes
    up to 1/(1 - mu) times larger, so long shallow valleys are crossed far
    faster. Second, oscillation cancels: if the gradient flips sign each step
    (as it does across a narrow ravine), successive contributions to v partly
    cancel and the zig-zag is damped. With mu = 0.9 the velocity is roughly the
    average of the last ten gradients.

    Setting `momentum=0.0` recovers plain SGD exactly, which is how the two are
    compared in `main`.
    """

    def __init__(self, learning_rate: float, momentum: float = 0.0) -> None:
        """Args:
        learning_rate: Step size.
        momentum: Decay factor mu in [0, 1). 0.0 means plain SGD.
        """
        self.learning_rate = learning_rate
        self.momentum = momentum
        # One velocity array per parameter, created on first use and matching
        # that parameter's shape.
        self._velocities: dict[str, np.ndarray] = {}

    def step(
        self, parameters: dict[str, np.ndarray], gradients: dict[str, np.ndarray]
    ) -> None:
        """Update every parameter in place, given its gradient.

        Args:
            parameters: Dict of parameter name to array; modified in place.
            gradients: Dict of the same keys to matching-shape gradients.
        """
        for name, parameter in parameters.items():
            gradient = gradients[name]

            if self.momentum == 0.0:
                # Plain SGD. `-=` keeps the update in place, so the arrays held
                # by the MLP are the ones being modified.
                parameter -= self.learning_rate * gradient
                continue

            if name not in self._velocities:
                self._velocities[name] = np.zeros_like(parameter)

            velocity = self._velocities[name]
            # v <- mu * v - lr * g, written in place to avoid reallocating.
            velocity *= self.momentum
            velocity -= self.learning_rate * gradient
            parameter += velocity


# --- Training ------------------------------------------------------------------


@dataclass
class TrainingHistory:
    """Per-epoch metrics recorded during training, for the loss curves."""

    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    validation_macro_f1: list[float] = field(default_factory=list)


def macro_f1(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    """Macro-averaged F1, computed here rather than imported, to stay self-contained.

    Per class: precision = TP / (TP + FP), recall = TP / (TP + FN),
    F1 = 2PR / (P + R). Macro F1 is the plain unweighted mean of the three,
    so the 12% negative class counts as much as the 60% neutral one.

    Args:
        true_labels: Integer labels, shape (N,).
        predicted_labels: Integer predictions, shape (N,).

    Returns:
        Macro F1 in [0, 1].
    """
    f1_scores = []
    for class_id in range(N_CLASSES):
        true_positives = int(
            ((predicted_labels == class_id) & (true_labels == class_id)).sum()
        )
        false_positives = int(
            ((predicted_labels == class_id) & (true_labels != class_id)).sum()
        )
        false_negatives = int(
            ((predicted_labels != class_id) & (true_labels == class_id)).sum()
        )

        # A class the model never predicts, and which never occurs, scores 0
        # rather than raising - matching scikit-learn's zero_division=0.
        precision = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives
            else 0.0
        )
        f1_scores.append(
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return float(np.mean(f1_scores))


def train(
    model: MLP,
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    validation_inputs: np.ndarray,
    validation_labels: np.ndarray,
    epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 0.1,
    momentum: float = 0.9,
    seed: int = DEFAULT_SEED,
    verbose: bool = True,
) -> TrainingHistory:
    """Train the network with mini-batch gradient descent.

    "Mini-batch" means each parameter update is computed from a small random
    subset rather than the whole training set. Full-batch descent gives an exact
    gradient but only one update per pass over the data; single examples give
    N updates per pass but a very noisy direction. Mini-batches sit between:
    32 examples give a gradient estimate good enough to head downhill, while
    still allowing ~92 updates per epoch here. The noise is not purely a cost
    either - it helps the optimiser escape poor local minima.

    The data is reshuffled every epoch so batches differ between passes; without
    that, the same fixed grouping of examples would repeat, and any quirk of the
    grouping would be reinforced.

    Args:
        model: The MLP to train, modified in place.
        train_inputs: Training embeddings, shape (N_train, D).
        train_labels: Training labels, shape (N_train,).
        validation_inputs: Validation embeddings, shape (N_val, D).
        validation_labels: Validation labels, shape (N_val,).
        epochs: Number of passes over the training set.
        batch_size: Examples per parameter update.
        learning_rate: Optimiser step size.
        momentum: Momentum coefficient; 0.0 gives plain SGD.
        seed: Seed for the epoch shuffling.
        verbose: Whether to print per-epoch progress.

    Returns:
        A `TrainingHistory` of per-epoch metrics.
    """
    optimiser = SGDMomentum(learning_rate=learning_rate, momentum=momentum)
    rng = np.random.default_rng(seed)
    history = TrainingHistory()
    n_examples = len(train_labels)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n_examples)

        for start in range(0, n_examples, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_inputs = train_inputs[batch_indices]
            batch_labels = train_labels[batch_indices]

            # The four lines that are the whole of training:
            _, cache = model.forward(batch_inputs)          # 1. forward
            gradients = model.backward(cache, batch_labels)  # 2. backward
            optimiser.step(model.parameters, gradients)      # 3. update
            # (4. there are no gradients to zero: `backward` returns fresh
            #  arrays each call rather than accumulating into stored ones, which
            #  is why numpy needs no equivalent of PyTorch's zero_grad().)

        # End of epoch: record loss on both splits, evaluated in one go.
        train_logits, _ = model.forward(train_inputs)
        validation_logits, _ = model.forward(validation_inputs)

        history.train_loss.append(cross_entropy_loss(train_logits, train_labels))
        history.validation_loss.append(
            cross_entropy_loss(validation_logits, validation_labels)
        )
        history.validation_macro_f1.append(
            macro_f1(validation_labels, validation_logits.argmax(axis=1))
        )

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"epoch {epoch:>3}  "
                f"train loss {history.train_loss[-1]:.4f}  "
                f"val loss {history.validation_loss[-1]:.4f}  "
                f"val macro F1 {history.validation_macro_f1[-1]:.4f}"
            )

    return history


def plot_loss_curves(history: TrainingHistory, destination: Path) -> None:
    """Save the training and validation loss curves as a PNG.

    Read the two curves together. Training loss falling while validation loss
    also falls means the network is learning something that generalises. The
    moment validation loss turns upward while training loss keeps dropping, the
    network has started memorising the training set rather than learning the
    task - that gap is overfitting, made visible.

    Args:
        history: Per-epoch metrics from `train`.
        destination: Path of the PNG to write; parent directory is created.
    """
    # Imported here so that importing this module does not require matplotlib.
    import matplotlib

    # Non-interactive backend: writes files without needing a display.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.train_loss) + 1)

    figure, axes = plt.subplots(figsize=(8, 5))
    axes.plot(epochs, history.train_loss, label="training loss")
    axes.plot(epochs, history.validation_loss, label="validation loss")

    # Mark the lowest validation loss - the point at which, on this evidence,
    # training should have stopped.
    best_epoch = int(np.argmin(history.validation_loss)) + 1
    axes.axvline(
        best_epoch,
        color="grey",
        linestyle="--",
        linewidth=1,
        label=f"best val loss (epoch {best_epoch})",
    )

    axes.set_xlabel("epoch")
    axes.set_ylabel("cross-entropy loss")
    axes.set_title("numpy MLP on frozen MiniLM embeddings")
    axes.legend()
    axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def load_embedded_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one split's cached embeddings and labels.

    Args:
        name: One of "train", "validation", "test".

    Returns:
        Tuple of (embeddings (N, D) as float64, integer labels (N,)).
    """
    frame: pd.DataFrame = load_split(name)
    # float64 to match the network's parameters and keep the gradient check exact.
    embeddings = embed_split(name).astype(np.float64)
    return embeddings, frame["label_id"].to_numpy()


def main() -> None:
    """CLI entry point: embed, train, report, and plot the loss curves."""
    parser = argparse.ArgumentParser(
        description="Train the from-scratch numpy MLP on frozen sentence embeddings.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--compare-momentum",
        action="store_true",
        help="Also train an identical network with plain SGD, for comparison.",
    )
    args = parser.parse_args()

    # Embedding the *test* split here too would be harmless (it computes vectors,
    # not predictions) but it is deliberately not done: nothing touches the test
    # set until the final step.
    train_inputs, train_labels = load_embedded_split("train")
    validation_inputs, validation_labels = load_embedded_split("validation")
    print(
        f"Train {train_inputs.shape}   Validation {validation_inputs.shape}   "
        f"({EMBEDDING_MODEL}, frozen)"
    )

    n_parameters = (
        EMBEDDING_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * N_CLASSES + N_CLASSES
    )
    print(
        f"Network {EMBEDDING_DIM} -> {HIDDEN_DIM} (ReLU) -> {N_CLASSES} (softmax), "
        f"{n_parameters:,} parameters"
    )
    print()

    if args.compare_momentum:
        print("Plain SGD (momentum = 0.0)")
        print("-" * 68)
        plain_model = MLP(seed=args.seed)
        plain_history = train(
            plain_model,
            train_inputs,
            train_labels,
            validation_inputs,
            validation_labels,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            momentum=0.0,
            seed=args.seed,
        )
        print()

    print(f"SGD with momentum = {args.momentum}")
    print("-" * 68)
    model = MLP(seed=args.seed)
    history = train(
        model,
        train_inputs,
        train_labels,
        validation_inputs,
        validation_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        seed=args.seed,
    )
    print()

    best_epoch = int(np.argmin(history.validation_loss)) + 1
    best_f1_epoch = int(np.argmax(history.validation_macro_f1)) + 1
    print("Validation results")
    print("-" * 68)
    print(f"macro F1 at final epoch   : {history.validation_macro_f1[-1]:.4f}")
    print(
        f"best macro F1             : {max(history.validation_macro_f1):.4f} "
        f"(epoch {best_f1_epoch})"
    )
    print(
        f"lowest validation loss    : {min(history.validation_loss):.4f} "
        f"(epoch {best_epoch})"
    )
    if args.compare_momentum:
        print(
            f"plain SGD macro F1        : "
            f"{plain_history.validation_macro_f1[-1]:.4f} (final epoch)"
        )
    print()

    destination = FIGURES_DIR / "mlp_loss_curves.png"
    plot_loss_curves(history, destination)
    print(f"Wrote loss curves to {destination}")
    print("Reminder: the test split has still not been touched.")


if __name__ == "__main__":
    main()
