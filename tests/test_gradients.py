"""Numerical gradient check for the hand-derived backprop in models/mlp_numpy.py.

This is the test that proves the maths is right. Everything else in Step 3 is
untrustworthy without it: a wrong derivative usually still *trains*, just worse,
so the bug shows up as a mediocre score rather than a crash. There is no way to
spot that by reading the loss curve.

The idea
--------
The derivative of the loss with respect to one weight is, by definition, how
much the loss changes when that weight changes a little. So the analytical
gradient can be checked against a brute-force measurement: nudge one weight by
a tiny epsilon, see what the loss does, divide.

We use the **central** difference:

    dL/dw  ~=  (L(w + eps) - L(w - eps)) / (2 * eps)

rather than the one-sided (L(w + eps) - L(w)) / eps. Taylor expanding both shows
why: in the one-sided form the second-order term survives and the error shrinks
only as O(eps), whereas in the central form the second-order terms are equal on
both sides and cancel, leaving error O(eps^2). For eps = 1e-5 that is the
difference between roughly 1e-5 and 1e-10 accuracy - and it is what lets the
tolerance below be tight enough to actually catch a subtle bug.

Comparison uses *relative* error,

    |analytical - numerical| / max(|analytical| + |numerical|, tiny)

not absolute error, because gradient magnitudes vary by orders of magnitude
across layers. An absolute tolerance would be far too lax on large gradients
and impossibly strict on small ones.

Why this is not how networks are trained
----------------------------------------
Finite differences need two full forward passes *per parameter*. This network
has 49,667 parameters, so one gradient would cost ~99,000 forward passes;
backprop computes all of them in a single backward pass, at roughly the cost of
one forward pass. That gap is the entire reason backprop exists. Finite
differences are strictly a correctness tool, used once on a deliberately tiny
network, and never in the training loop.
"""

from __future__ import annotations

import numpy as np
import pytest

from models.mlp_numpy import MLP, cross_entropy_loss, log_softmax, softmax

# A deliberately small network. The check is O(number of parameters), and
# correctness of the derivation does not depend on the layer sizes - if the
# chain rule is right for 7 -> 5 -> 3 it is right for 384 -> 128 -> 3.
INPUT_DIM = 7
HIDDEN_DIM = 5
N_CLASSES = 3
BATCH_SIZE = 11

# Step size for the finite difference. Too large and the O(eps^2) truncation
# error dominates; too small and catastrophic cancellation does - subtracting
# two nearly equal float64 values destroys significant digits. 1e-5 sits in the
# sweet spot for float64.
EPSILON = 1e-5

# SPEC.md asks for a match to ~1e-6. With float64 and central differences the
# error actually lands nearer 1e-10, so this tolerance has plenty of margin
# while still being tight enough that a genuinely wrong derivative fails it.
TOLERANCE = 1e-6


def _make_fixture(seed: int = 0) -> tuple[MLP, np.ndarray, np.ndarray]:
    """Build a small network with random inputs and labels.

    Returns:
        Tuple of (model, inputs of shape (N, D), integer labels of shape (N,)).
    """
    rng = np.random.default_rng(seed)
    model = MLP(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=N_CLASSES,
        seed=seed,
    )
    inputs = rng.normal(size=(BATCH_SIZE, INPUT_DIM))
    labels = rng.integers(0, N_CLASSES, size=BATCH_SIZE)
    return model, inputs, labels


def _loss_at(model: MLP, inputs: np.ndarray, labels: np.ndarray) -> float:
    """Forward pass and loss, with no gradient computation."""
    logits, _ = model.forward(inputs)
    return cross_entropy_loss(logits, labels)


def _numerical_gradient(
    model: MLP,
    parameter: np.ndarray,
    inputs: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Estimate dL/d(parameter) elementwise by central finite differences.

    Args:
        model: The network; its parameters are perturbed and restored in place.
        parameter: The array to differentiate with respect to. Must be one of
            the model's actual parameter arrays, not a copy, so that mutating it
            changes what the forward pass sees.
        inputs: Input batch.
        labels: Integer labels.

    Returns:
        Array of the same shape as `parameter`, holding the estimated gradient.
    """
    gradient = np.zeros_like(parameter)

    # `np.nditer` with multi_index walks every element of an array of any rank,
    # so this works unchanged for the 2-D weights and the 1-D biases.
    iterator = np.nditer(parameter, flags=["multi_index"], op_flags=[["readwrite"]])
    while not iterator.finished:
        index = iterator.multi_index
        original_value = parameter[index]

        parameter[index] = original_value + EPSILON
        loss_plus = _loss_at(model, inputs, labels)

        parameter[index] = original_value - EPSILON
        loss_minus = _loss_at(model, inputs, labels)

        # Restore before moving on, so each element is perturbed in isolation.
        parameter[index] = original_value

        gradient[index] = (loss_plus - loss_minus) / (2 * EPSILON)
        iterator.iternext()

    return gradient


def _relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Largest elementwise relative difference between two gradient arrays.

    Args:
        a: First array.
        b: Second array, same shape.

    Returns:
        max |a - b| / max(|a| + |b|, 1e-12), as a float. The floor prevents a
        division by zero where both gradients are legitimately zero.
    """
    denominator = np.maximum(np.abs(a) + np.abs(b), 1e-12)
    return float(np.max(np.abs(a - b) / denominator))


@pytest.mark.parametrize("parameter_name", ["W1", "b1", "W2", "b2"])
def test_analytical_gradient_matches_numerical(parameter_name: str) -> None:
    """Backprop must agree with finite differences for every parameter.

    Parametrised per parameter so a failure names the exact array whose
    derivative is wrong, which is most of the debugging done for you.
    """
    model, inputs, labels = _make_fixture()

    _, cache = model.forward(inputs)
    analytical = model.backward(cache, labels)[parameter_name]

    numerical = _numerical_gradient(
        model, model.parameters[parameter_name], inputs, labels
    )

    assert analytical.shape == numerical.shape, (
        f"{parameter_name}: gradient shape {analytical.shape} does not match "
        f"parameter shape {numerical.shape}"
    )

    error = _relative_error(analytical, numerical)
    assert error < TOLERANCE, (
        f"{parameter_name}: relative error {error:.3e} exceeds {TOLERANCE:.0e}. "
        f"The hand-derived gradient disagrees with finite differences, so the "
        f"backprop derivation is wrong."
    )


def test_gradient_check_would_catch_a_wrong_derivative() -> None:
    """The check must be able to fail - a test that cannot fail proves nothing.

    Deliberately corrupts one gradient and confirms the comparison rejects it.
    Without this, a bug making `_relative_error` always return 0 would leave
    every check above passing vacuously.
    """
    model, inputs, labels = _make_fixture()

    _, cache = model.forward(inputs)
    analytical = model.backward(cache, labels)["W2"]
    numerical = _numerical_gradient(model, model.W2, inputs, labels)

    # A plausible bug: forgetting to divide by the batch size in `backward`.
    corrupted = analytical * BATCH_SIZE

    assert _relative_error(analytical, numerical) < TOLERANCE
    assert _relative_error(corrupted, numerical) > TOLERANCE


def test_softmax_rows_sum_to_one() -> None:
    """Softmax must produce a probability distribution over each row."""
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, N_CLASSES)) * 10
    probabilities = softmax(logits)

    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities >= 0).all()


def test_log_softmax_survives_extreme_logits() -> None:
    """The log-sum-exp form must not overflow or underflow where naive softmax does.

    The logits here (+800 and -800) are chosen to break the textbook
    implementation: exp(800) is `inf` in float64 and exp(-800) is exactly 0.0,
    so `exp(z) / sum(exp(z))` yields nan. The stable version must return finite
    numbers throughout.
    """
    logits = np.array([[800.0, -800.0, 0.0], [-800.0, -800.0, -800.0]])

    log_probabilities = log_softmax(logits)
    assert np.isfinite(log_probabilities).all()

    probabilities = softmax(logits)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    # And confirm the naive formulation really does fail on this input, so the
    # test is demonstrating a real hazard rather than an imagined one.
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    assert not np.isfinite(naive).all()


def test_loss_matches_hand_computed_value() -> None:
    """Cross-entropy on a known input must equal the value computed by hand.

    With logits [0, 0, 0] every class has probability 1/3, so the loss is
    -log(1/3) = log(3) ~= 1.0986 regardless of which label is correct. This
    pins the absolute scale of the loss, which the gradient check cannot: an
    implementation off by a constant factor would still pass a gradient check
    of its own derivative.
    """
    logits = np.zeros((4, N_CLASSES))
    labels = np.array([0, 1, 2, 0])

    assert cross_entropy_loss(logits, labels) == pytest.approx(np.log(3))
