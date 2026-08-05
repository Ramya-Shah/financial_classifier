# Financial sentiment classification: baseline to fine-tuned transformer

Classifying English financial news sentences as **negative / neutral / positive**,
built up through three models of increasing sophistication in order to measure
what each level of complexity actually buys:

1. TF-IDF + logistic regression (the baseline that has to be beaten)
2. A neural network written from scratch in numpy, with hand-derived backprop
3. Fine-tuned DistilBERT

> **Status: Step 5 of 6 complete.** All three models are trained and evaluated —
> see [results.md](results.md) for the results table, confusion matrices and
> error analysis. The FastAPI endpoint and the full README are Step 6.

## Data

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)
(Malo et al., 2014), config `sentences_66agree`: sentences where at least 66% of
the annotator panel agreed on the label. Higher agreement means cleaner labels
but less data; 66% is the middle setting.

The dataset ships no official train/test split, so this project creates its own:
**stratified 70/15/15, seed 42**, committed to [`data/splits/`](data/splits/) so
that every reported number is reproducible from a clean clone.

| | sentences |
|---|---|
| read from source archive | 4,217 |
| duplicates removed | 6 |
| **usable (unique)** | **4,211** |
| train / validation / test | 2,947 / 632 / 632 |

Deduplication happens **before** splitting. The same sentence appearing in both
train and test is label leakage, and it would quietly inflate every number in
the project.

### Class distribution

| label | count | share |
|---|---|---|
| negative | 514 | 12.2% |
| neutral | 2,529 | 60.1% |
| positive | 1,168 | 27.7% |

Neutral dominates. A model that predicted `neutral` for every sentence would
score ~60% accuracy while being completely useless, which is why the headline
metric for this project is **macro F1** — the unweighted mean of the three
per-class F1 scores — and not accuracy. Accuracy is reported alongside it purely
as the contrasting, misleading number.

## Test set discipline

**The test set is touched exactly once, at the very end of the project.**

All model selection — which model, which hyperparameters, whether a change
helped — happens on the **validation** set. A test set only gives an honest
estimate of real-world performance for as long as it has had no influence on
the model; evaluate against it repeatedly and keep the best result, and you have
fitted your choices to it, so the score becomes optimistic rather than honest.
Validation is the set we are allowed to overfit to, which is precisely why a
second untouched set is kept.

## Setup (Windows, cmd.exe)

```
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

## Reproducing the splits

```
python -m data.load
python -m data.split
```

`data.load` reports duplicates and the class distribution. `data.split` writes
`data/splits/{train,validation,test}.csv`. The split is deterministic: rerunning
it reproduces byte-identical files.

## Environment note

SPEC.md specifies Python 3.11; this machine has **Python 3.14**, and the project
runs on it (`torch` 2.13 publishes cp314 wheels). Nothing here depends on the
version difference.

## Repo layout

```
data/         load.py, split.py, splits/ (committed, so results are reproducible)
models/
  baseline.py       # TF-IDF + logistic regression
  mlp_numpy.py      # hand-written MLP + backprop
  distilbert.py     # fine-tuning, explicit training loop
eval/         metrics.py, confusion.py, error_analysis.py
serve/        app.py
notebooks/    finetune_colab.ipynb
figures/      confusion matrices, training curves
results.md, README.md, STUDY.md
```

## License

MIT — see [LICENSE](LICENSE). The Financial PhraseBank dataset itself is
distributed by its authors under CC BY-NC-SA 3.0.
