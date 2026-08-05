# Financial sentiment classification: baseline to fine-tuned transformer

Classifies English financial news sentences as **negative / neutral / positive**,
built up through three models of increasing sophistication in order to measure
what each level of complexity actually buys. **The headline finding: a
fine-tuned DistilBERT reaches 0.888 macro F1 on validation against 0.737 for a
TF-IDF + logistic regression baseline — it removes 57% of the baseline's errors —
but it is ~95× slower per sentence, and a numpy MLP over frozen sentence
embeddings sits in between at 0.829 for 9.5 ms, capturing two thirds of the
total gain for a fifth of the latency.**

## Results

**On the held-out test set, evaluated once after every decision was final:
DistilBERT 0.8917 macro F1, the numpy MLP 0.7792, the TF-IDF baseline 0.7349.**

Everything below is the validation split (632 sentences) that all model
selection was done on. Full analysis, including the test evaluation and what
moved between the two, is in [results.md](results.md).

| model | macro F1 | accuracy | acc − macro F1 | F1 neg | F1 neu | F1 pos | errors | latency (ms/sentence) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.7372 | 0.7801 | +0.0428 | 0.6928 | 0.8503 | 0.6685 | 139 / 632 | **0.5** |
| numpy MLP (frozen embeddings) | 0.8292 | 0.8639 | +0.0347 | 0.7843 | 0.9126 | 0.7907 | 86 / 632 | 9.5 |
| **DistilBERT (fine-tuned)** | **0.8875** | **0.9051** | **+0.0176** | **0.8718** | **0.9351** | **0.8555** | **60 / 632** | 47.3 |
| _always predict "neutral"_ | _0.2503_ | _0.6013_ | _+0.3509_ | _0.0_ | _0.7510_ | _0.0_ | _252 / 632_ | _~0_ |

**Macro F1 is the headline metric, not accuracy.** 60% of this dataset is
neutral, so a model that ignores its input and always answers "neutral" scores
0.60 accuracy while being useless — the last row above. Macro F1 averages the
three per-class F1 scores unweighted, so the 12% negative class counts as much
as the 60% neutral one, and that model scores 0.25. Accuracy is reported
alongside purely as the contrasting, misleading number.

The `acc − macro F1` column narrows monotonically across the three models. That
is a second finding: the better models are not just more accurate, they are more
*even* across classes. Most of the gain is earned on the weakest classes —
negative F1 improves by +0.179 across the three models while neutral improves by
only +0.085.

## The three-model progression

Each model differs from the last in exactly one interesting way:

1. **TF-IDF + logistic regression** knows *words*. Two sentences are similar if
   they share literal vocabulary, so "profit rose" and "earnings climbed" are
   unrelated to it. One weight per term per class, so it is fully readable — its
   top negative features are `down`, `decreased`, `fell`, and its top positive
   ones are `increased`, `rose`, `grew`.
2. **A numpy MLP over frozen sentence embeddings** knows *meanings*. Each
   sentence is encoded once by a pretrained `all-MiniLM-L6-v2` into 384 numbers,
   and a 384 → 128 → 3 network is trained on those frozen vectors. Forward pass,
   cross-entropy and backprop are all hand-derived — no autograd — and a
   numerical gradient check proves the maths. Almost the entire +0.092 gain
   comes from the change of representation, not from the network.
3. **Fine-tuned DistilBERT** knows *meanings for this task*. The gradient flows
   back into the encoder, so the representation itself reshapes around financial
   language instead of staying generic.

## Confusion matrices

![confusion matrices](figures/confusion_matrices_validation.png)

Cells show the count and its share of the true-class row, so the diagonal
percentages are per-class recall.

Note where the errors are *not*. Direct polarity flips — negative called
positive or vice versa — fall from 26 to 19 to 11 across the three models. The
other 49 of DistilBERT's 60 errors involve the neutral class. **The hard problem
in this dataset is not telling good news from bad; it is telling either of them
from no news at all.**

## Data

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)
(Malo et al., 2014), config `sentences_66agree`: sentences where at least 66% of
the annotator panel agreed. Higher agreement means cleaner labels but less data;
66% is the middle setting of the four available.

The dataset ships no official train/test split, so this project creates its own:
**stratified 70/15/15, seed 42**, committed to [`data/splits/`](data/splits/) so
every number here is reproducible from a clean clone. Re-running the split
produces byte-identical files.

| | sentences | | label | count | share |
|---|---|---|---|---|---|
| read from source archive | 4,217 | | negative | 514 | 12.2% |
| duplicates removed | 6 | | neutral | 2,529 | 60.1% |
| **usable (unique)** | **4,211** | | positive | 1,168 | 27.7% |
| train / validation / test | 2,947 / 632 / 632 | | | | |

Deduplication happens **before** splitting. The same sentence in both train and
test is label leakage that would quietly inflate every number in the project.

## Test set discipline

**The test set is touched exactly once, at the very end.**

All model selection — which model, which hyperparameters, whether a change
helped — happens on the **validation** set. A test set gives an honest estimate
of real-world performance only for as long as it has had no influence on the
model; evaluate against it repeatedly and keep the best result, and you have
fitted your choices to it, so the score becomes optimistic rather than honest.
Validation is the set we are allowed to overfit to, which is precisely why a
second untouched set is kept.

## Setup (Windows, cmd.exe)

Requires Python 3.11 or later. From a clean clone:

```
git clone <your-repo-url> fin-ml
cd fin-ml
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### Reproduce everything

```
python -m data.load
python -m data.split
python -m models.baseline
python -m pytest
python -m models.mlp_numpy
python -m models.distilbert --mode train
python -m eval.metrics
python -m eval.confusion
python -m eval.error_analysis
```

The splits are already committed, so `data.split` only confirms it reproduces
them. `pytest` runs the numerical gradient check that proves the hand-derived
backprop is correct.

**One thing a clean clone does not have: the fine-tuned DistilBERT weights.**
They are 255 MB and gitignored. Either produce them locally with
`python -m models.distilbert --mode train` (~20 minutes on CPU), or run
[`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) on Colab's
free T4 (~4 minutes) and unzip the download into `checkpoints/distilbert\`. The
notebook imports `train_model` from this repo rather than reimplementing it, so
there is exactly one training loop in the project. Everything else in the list
above runs without it.

## Serving

```
uvicorn serve.app:app --reload
```

Then open http://127.0.0.1:8000/docs for interactive API docs. The model is
loaded once at startup, not per request — loading takes ~1 second against ~47 ms
to classify a sentence.

**`GET /health`** — readiness, and whether the model actually loaded.

**`POST /predict`**

```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" ^
  -d "{\"text\":\"Operating profit fell to EUR 1.2 mn from EUR 2.7 mn a year earlier.\"}"
```

```json
{
  "label": "negative",
  "confidence": 0.9681,
  "all_scores": {"negative": 0.9681, "neutral": 0.0176, "positive": 0.0143}
}
```

**`POST /predict/batch`** takes `{"texts": [...]}` (1–256 sentences) and returns
a list of the same objects, in order. Prefer it over looping: the sentences go
through the model as one batch, which measured ~4–5× lower cost per sentence.

Requests are validated by Pydantic, so a missing field, a blank or
whitespace-only sentence, or an oversized batch is rejected with a 422 and a
precise message. If the checkpoint is missing the service still starts, reports
itself `degraded` on `/health`, and returns 503 with an actionable message —
easier to diagnose than a container that exits on boot.

## Repo layout

```
data/         load.py, split.py, splits/ (committed, so results are reproducible)
models/
  baseline.py       # TF-IDF + logistic regression
  mlp_numpy.py      # hand-written MLP + backprop
  distilbert.py     # fine-tuning, explicit training loop
eval/         metrics.py, confusion.py, error_analysis.py
serve/        app.py
tests/        test_gradients.py   # the numerical gradient check
notebooks/    finetune_colab.ipynb
figures/      confusion matrices, training curves, worst_errors.md
results.md, README.md, STUDY.md
```

## What I would do next

In rough order of expected value, based on what the
[error analysis](results.md#error-analysis) actually found rather than on what
is fashionable:

- **Domain-adaptive pretraining.** The largest single error bucket — 7 of the 20
  worst mistakes — is sentences carrying real sentiment with no sentiment word in
  them, where the label needs world knowledge ("the contracts of 96 employees
  will be ended" is bad news). That is a knowledge gap, not a language gap.
  Continuing masked-language-model pretraining on a large corpus of unlabelled
  financial news before fine-tuning targets it directly, and is why models like
  FinBERT exist.
- **Calibration.** All twenty of the worst errors were made at ≥0.92 confidence.
  Temperature scaling fitted on validation is cheap and would make the
  `confidence` field the API returns actually mean something.
- **Larger models.** `bert-base` or `roberta-base` (~110M parameters against
  DistilBERT's 66M), or a modern instruction-tuned LLM few-shot, would likely add
  a couple of points. This is deliberately not first: it costs proportionally
  more latency, and it does not address the knowledge gap above.
- **Aspect-based sentiment.** Two of the worst errors are sentences that are good
  for one party and bad for another ("the prices of stainless steel also rose").
  There is no fact of the matter in the text. Predicting sentiment *towards a
  named entity* rather than for the sentence as a whole is the only principled
  fix.
- **Report a range, not a point.** Fine-tuning varies by one to two points of
  macro F1 between seeds. Running 3–5 seeds and reporting mean and spread would
  make the headline number defensible; a single run is one sample.
- **Cross-validation instead of a single split.** With 4,211 sentences, k-fold
  would give tighter estimates and would let me settle small comparisons that the
  current 632-sentence validation set cannot — the unigram-vs-bigram choice in
  the baseline came out inside the noise.

## License

MIT — see [LICENSE](LICENSE). The Financial PhraseBank dataset itself is
distributed by its authors under CC BY-NC-SA 3.0.
