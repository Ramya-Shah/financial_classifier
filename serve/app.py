"""FastAPI service for financial sentiment classification.

Serves the fine-tuned DistilBERT, which is the best model on validation
(macro F1 0.8875; see results.md).

Start it with:

    uvicorn serve.app:app --reload

then open http://127.0.0.1:8000/docs for the generated interactive API docs.

Endpoints
---------
    GET  /health         readiness, and whether the model actually loaded
    POST /predict        one sentence  -> label, confidence, all_scores
    POST /predict/batch  many sentences -> a list of the same

Why the model is loaded once, at startup
----------------------------------------
Loading the fine-tuned checkpoint means reading 255 MB from disk and
initialising 66 million parameters - roughly a second, against the ~47 ms it
takes to actually classify a sentence. Doing that inside the request handler
would make every request about twenty times slower than it needs to be, and
would hold a second copy of the model in memory for every concurrent request,
which is how a service falls over under load.

So it is loaded once in the `lifespan` handler below, before the first request
is accepted, and every request reuses it. `lifespan` is the modern replacement
for the deprecated `@app.on_event("startup")` decorator; the code before `yield`
runs at startup, the code after runs at shutdown.

A note on concurrency: the endpoints are defined with `def` rather than
`async def`. FastAPI runs plain `def` handlers in a threadpool, which is what we
want, because a torch forward pass is blocking CPU work. Declaring them
`async def` would run them directly on the event loop and block every other
request for the duration of each inference.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from data.load import LABEL_NAMES

# Cap on how many sentences one batch request may carry. Without a limit, a
# single request could ask for a million sentences and exhaust memory.
MAX_BATCH_SIZE = 256


# --- Model holder --------------------------------------------------------------


@dataclass
class ModelBundle:
    """The loaded model and everything needed to run it."""

    model: Any
    tokenizer: Any
    device: Any


class ModelState:
    """Holds the loaded model, or the reason it could not be loaded.

    Kept as a small object rather than a bare global so that the failure case
    has somewhere to live: if the checkpoint is missing we still want the
    service to start and report itself unhealthy, rather than crash on boot with
    a stack trace. A container that starts and fails its health check is much
    easier to diagnose than one that exits immediately.
    """

    def __init__(self) -> None:
        self.bundle: ModelBundle | None = None
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        """Whether the model loaded successfully."""
        return self.bundle is not None

    def require(self) -> ModelBundle:
        """Return the loaded bundle, or raise a 503 explaining why there is none.

        Returns:
            The loaded `ModelBundle`.

        Raises:
            HTTPException: 503 if the model is unavailable.
        """
        if self.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Model unavailable: {self.load_error}. Train or download the "
                    f"fine-tuned checkpoint first - see the README."
                ),
            )
        return self.bundle


model_state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model before serving, and release it on shutdown."""
    # Imported here rather than at module scope so that importing this module
    # (to read the docs, or in a test) does not pull in torch.
    from models.distilbert import load_finetuned

    try:
        model, tokenizer, device = load_finetuned()
        model_state.bundle = ModelBundle(
            model=model, tokenizer=tokenizer, device=device
        )
        print(f"Model loaded on {device}")
    except (FileNotFoundError, OSError) as error:
        # Deliberately not re-raised: see ModelState's docstring.
        model_state.load_error = str(error)
        print(f"WARNING: model failed to load: {error}")

    yield

    model_state.bundle = None


app = FastAPI(
    title="Financial sentiment classification",
    description=(
        "Classifies financial news sentences as negative, neutral or positive "
        "using a DistilBERT model fine-tuned on Financial PhraseBank."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --- Request and response schemas ----------------------------------------------
#
# Pydantic models are not decoration. FastAPI uses them to validate every
# incoming request before the handler runs, to serialise the response, and to
# generate the OpenAPI schema behind /docs. A request with a missing or
# wrong-typed field is rejected with a 422 and a precise message, and no
# hand-written validation code is needed for it.


class PredictRequest(BaseModel):
    """One sentence to classify."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="The sentence to classify.",
        examples=["Operating profit fell to EUR 1.2 mn from EUR 2.7 mn a year earlier."],
    )

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        """Reject strings that are only whitespace.

        `min_length` alone would accept "   ", which is not a sentence and
        would produce a meaningless prediction rather than an error.
        """
        if not value.strip():
            raise ValueError("text must not be blank or whitespace only")
        return value


class BatchPredictRequest(BaseModel):
    """Several sentences to classify in one request."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"Sentences to classify (1 to {MAX_BATCH_SIZE}).",
        examples=[["Net sales rose 12%.", "The company operates 12 stores."]],
    )

    @field_validator("texts")
    @classmethod
    def none_may_be_blank(cls, value: list[str]) -> list[str]:
        """Reject the batch if any element is blank."""
        for index, text in enumerate(value):
            if not text.strip():
                raise ValueError(f"texts[{index}] must not be blank or whitespace only")
        return value


class Prediction(BaseModel):
    """The model's verdict on one sentence."""

    label: str = Field(
        ..., description="Predicted class: negative, neutral or positive."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability assigned to the predicted label.",
    )
    all_scores: dict[str, float] = Field(
        ...,
        description="Probability for every class; sums to 1.",
    )


class BatchPrediction(BaseModel):
    """Predictions for a batch, in the same order as the request."""

    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """Service readiness."""

    status: str
    model_loaded: bool
    model_name: str
    labels: list[str]
    detail: str | None = None


# --- Helpers -------------------------------------------------------------------


def _to_prediction(probabilities: np.ndarray) -> Prediction:
    """Turn one row of class probabilities into a `Prediction`.

    Args:
        probabilities: Array of shape (3,), ordered as `LABEL_NAMES`.

    Returns:
        The populated response model.
    """
    best = int(probabilities.argmax())
    return Prediction(
        label=LABEL_NAMES[best],
        confidence=float(probabilities[best]),
        all_scores={
            name: float(probability)
            for name, probability in zip(LABEL_NAMES, probabilities)
        },
    )


def _classify(texts: list[str]) -> np.ndarray:
    """Run the model over a list of sentences.

    Args:
        texts: Sentences to classify.

    Returns:
        Array of shape (len(texts), 3) of class probabilities.

    Raises:
        HTTPException: 503 if the model is unavailable, 500 if inference fails.
    """
    bundle = model_state.require()

    from models.distilbert import predict

    try:
        return predict(texts, bundle.model, bundle.tokenizer, bundle.device)
    except Exception as error:  # noqa: BLE001 - surfaced as a 500, not swallowed
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {error}",
        ) from error


# --- Endpoints -----------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report whether the service is ready to serve predictions."""
    return HealthResponse(
        status="ok" if model_state.is_ready else "degraded",
        model_loaded=model_state.is_ready,
        model_name="distilbert-base-uncased (fine-tuned)",
        labels=list(LABEL_NAMES),
        detail=model_state.load_error,
    )


@app.post("/predict", response_model=Prediction)
def predict_one(request: PredictRequest) -> Prediction:
    """Classify a single sentence.

    Args:
        request: Body containing the sentence.

    Returns:
        The predicted label, its confidence, and the score for every class.
    """
    probabilities = _classify([request.text])
    return _to_prediction(probabilities[0])


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(request: BatchPredictRequest) -> BatchPrediction:
    """Classify several sentences in one request.

    Worth using rather than looping over `/predict`: the sentences go through
    the model as a single batch, so the per-sentence cost is much lower than
    the ~47 ms a lone request takes.

    Args:
        request: Body containing the list of sentences.

    Returns:
        Predictions in the same order as the input.
    """
    probabilities = _classify(request.texts)
    return BatchPrediction(
        predictions=[_to_prediction(row) for row in probabilities]
    )
