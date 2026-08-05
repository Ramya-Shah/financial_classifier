# Results

Model selection and all analysis below are on the **validation** split (632
sentences). The **test** split was evaluated once, after every modelling
decision was final; those numbers are in
[The one test evaluation](#the-one-test-evaluation) at the end.

Reproduce with:

```
python -m eval.metrics
python -m eval.confusion
python -m eval.error_analysis
```

## The table

| model | macro F1 | accuracy | acc − macro F1 | F1 negative | F1 neutral | F1 positive | errors | latency (ms/sentence) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.7372 | 0.7801 | +0.0428 | 0.6928 | 0.8503 | 0.6685 | 139 / 632 | **0.5** |
| numpy MLP (frozen embeddings) | 0.8292 | 0.8639 | +0.0347 | 0.7843 | 0.9126 | 0.7907 | 86 / 632 | 9.5 |
| **DistilBERT (fine-tuned)** | **0.8875** | **0.9051** | **+0.0176** | **0.8718** | **0.9351** | **0.8555** | **60 / 632** | 47.3 |
| _always predict "neutral"_ | _0.2503_ | _0.6013_ | _+0.3509_ | _0.0_ | _0.7510_ | _0.0_ | _252 / 632_ | _~0_ |

Latency is measured one sentence at a time on CPU, not batched, because that is
what a `POST /predict` endpoint actually experiences. It includes everything the
model needs in production — for the MLP that means running the MiniLM sentence
encoder as well as the network, since a raw sentence cannot be classified
without it. Batched throughput would be far better for all three and would not
answer the question this column is asking.

## The finding

**Each step up in sophistication bought a real, comfortably-sized gain, and the
fine-tuned transformer won clearly.** Macro F1 went 0.737 → 0.829 → 0.888:
+0.092 for changing the input representation, then +0.058 more for letting that
representation adapt to the task. DistilBERT makes 60 errors where the baseline
makes 139, so **57% of the baseline's mistakes are gone**.

That is the expected ordering, and it is worth saying plainly that it did not
have to come out this way — a baseline that held up would have been just as
publishable a result. It did not hold up here.

The three models differ in exactly one interesting way, and the progression is
clean:

- **TF-IDF** knows *words*. Two sentences are similar if they share literal
  vocabulary, so "profit rose" and "earnings climbed" are unrelated to it.
- **The MLP on frozen embeddings** knows *meanings*. The sentence encoder was
  pretrained to place sentences with similar meanings near each other, so those
  two sentences now land in nearly the same place. The classifier on top is
  barely more powerful than the baseline's — almost the entire +0.092 comes from
  the change of representation, not from the network.
- **DistilBERT** knows *meanings for this task*. Fine-tuning lets the gradient
  flow back into the encoder, so the representation itself reshapes around
  financial language rather than staying generic.

**The cost is the other half of the finding.** DistilBERT is ~95× slower per
sentence than the baseline and needs a 255 MB checkpoint, against a few hundred
KB of vocabulary and coefficients. At 47 ms/sentence single-threaded it serves
roughly 21 sentences/second per core. Whether +0.15 macro F1 is worth that
depends entirely on the application: for a nightly batch job over a news feed it
obviously is; for a latency-budgeted path at high QPS the MLP at 9.5 ms is a
genuinely reasonable middle point, and it retains two thirds of the total gain.

### One asymmetry to be aware of

DistilBERT is reported at its **best epoch by validation macro F1** (epoch 3 of
4), which is what SPEC.md asked for. The numpy MLP is reported at its **final
epoch**, because no checkpoint-selection rule was specified for it. Applying the
same rule to the MLP would raise it from 0.8292 to 0.8341 — not enough to change
any conclusion, but the two rows are not selected identically and it would be
wrong to imply otherwise.

## What the accuracy / macro-F1 gap shows

The `acc − macro F1` column is the class imbalance made visible, and it is the
most informative column in the table after macro F1 itself.

Accuracy is a **per-sentence** average, so it is dominated by whichever class has
the most sentences — here neutral, at 60.1% of the data, which is also the class
every model handles best. Macro F1 is a **per-class** average, so the 12.2%
negative class counts exactly as much as the 60.1% neutral one. When a model is
much better on the majority class than on the rare ones, accuracy floats above
macro F1; when it performs evenly, the two converge.

The `always predict "neutral"` row is the reductio. It scores **0.6013
accuracy** — which sounds like a model that half works — while being completely
useless, and its macro F1 of 0.2503 says so. Its gap of +0.351 is the largest
possible expression of the problem. Any metric that can be satisfied by ignoring
the input is the wrong metric.

The real models then line up in order:

| | gap |
|---|---|
| TF-IDF + logistic regression | +0.0428 |
| numpy MLP | +0.0347 |
| DistilBERT | +0.0176 |

**The gap shrinks monotonically as the models improve, and that is a second,
independent finding.** The better models are not merely more accurate; they are
more *even*. Look at where it comes from — the spread between the best and worst
per-class F1:

| | F1 neutral | worst class F1 | spread |
|---|---|---|---|
| TF-IDF + logistic regression | 0.8503 | 0.6685 (positive) | 0.182 |
| numpy MLP | 0.9126 | 0.7843 (negative) | 0.128 |
| DistilBERT | 0.9351 | 0.8555 (positive) | 0.080 |

Neutral F1 improves modestly across the three models (0.850 → 0.935, +0.085),
while negative F1 improves far more (0.693 → 0.872, +0.179). Most of the
headline gain is being earned on the classes that were weakest, which is
precisely what macro F1 is designed to reward and what accuracy alone would have
under-reported. Ranking these models by accuracy would have produced the same
ordering here, but a much flatter picture of the difference between them — 0.780
→ 0.905 rather than 0.737 → 0.888.

## Confusion matrices

![confusion matrices](figures/confusion_matrices_validation.png)

Cells show the count and that count as a share of its true-class row, so the
diagonal percentages are per-class recall.

The striking thing is **where the errors are not**. Direct polarity flips —
calling a negative sentence positive or vice versa — are rare and getting rarer:
26 of the baseline's 139 errors, 19 of the MLP's 86, and 11 of DistilBERT's 60.
The remaining 49 of DistilBERT's 60 errors involve the neutral class in one
direction or the other.

So the hard problem in this dataset is not telling good news from bad. It is
**telling either of them from no news at all** — deciding whether a sentence
carries sentiment, not which sentiment it carries. Every model's single most
common error is a neutral/directional confusion:

| model | most common error | count |
|---|---|---|
| TF-IDF + logistic regression | true neutral → predicted positive | 47 |
| numpy MLP | true positive → predicted neutral | 29 |
| DistilBERT | true neutral → predicted positive | 20 |

There is also a visible change in the *direction* of the bias. The baseline
over-predicts sentiment, pushing neutral sentences out to positive (47 times) —
unsurprising given `class_weight='balanced'` is actively penalising it for
favouring the majority class. The MLP, which has no class weighting, leans the
other way and swallows positives into neutral (29 times). DistilBERT is the most
balanced of the three, but still errs slightly towards reading sentiment into
neutral sentences.

## Error analysis

The twenty most confident mistakes of the best model, ranked by the probability
it assigned to its wrong answer. The full ranked table is in
[figures/worst_errors.md](figures/worst_errors.md); regenerate it with
`python -m eval.error_analysis`.

Ranking by confidence rather than sampling at random is deliberate. A mistake
made at 51% confidence is the model correctly signalling that a sentence is
hard, and a system with a review queue could route it to a human. A mistake made
at 99% confidence is the model being confidently and silently wrong, which is
the failure that causes actual damage.

**Every one of the top twenty was made at ≥0.92 confidence, and seven at ≥0.98.**
That is a calibration problem in its own right, and it is consistent with what
the training curves showed for both neural models: validation loss rising while
macro F1 held or improved, which is the signature of a model becoming
overconfident rather than more wrong. Anything downstream that thresholds on
these probabilities — "only auto-file the ones above 0.95" — would be badly
served. Temperature scaling on the validation set would be the standard fix and
is the first thing I would add.

SPEC.md suggested four causes. All four are present, but they accounted for only
seven of the twenty errors, so three further buckets were added rather than
forcing sentences into categories that did not fit. The largest bucket is one
the spec did not anticipate.

### Sentiment is present but never lexicalised — 7 of 20

The single biggest cause, and the most interesting. Nothing in these sentences
is a sentiment word; recovering the label requires world knowledge rather than
reading. *"The contracts of the employees, 96 of whom are blue-collar workers,
will be ended between March and August 2011"* is labelled negative, and correctly
so — that is 96 people losing their jobs — but the sentence is written in flat
administrative register with no negative vocabulary at all, and the model
answered neutral at 0.988. The same pattern drives *"YIT says the acquisition is
a part of its strategy for expansion"* (positive: expansion is good news),
*"Industry Investment is very interested in Glaston's solar energy projects"*
(positive: investor interest is good news), and a bare recitation of figures
where revenue went from EUR 414.9m to EUR 480.7m — labelled positive, but only if
you compare the two numbers and know which is the current year. Notably, six of
these seven are the model answering **neutral** when a label was expected. The
model has learned the vocabulary of sentiment very well and has not learned the
*economics* that makes an untagged fact good or bad news. This is the bucket
that would benefit most from domain-adaptive pretraining on financial text.

### Mixed signals inside one sentence — 4 of 20

The sentence reports movement in both directions and the gold label is the net
effect. *"Rinkuskiai's beer sales fell by 6.5 per cent to 4.16 million litres,
while Kauno Alus' beer sales jumped by 6.9 per cent"* is labelled neutral — one
company down, another up, no overall verdict — and the model latched onto "fell"
and answered negative at 0.959. A market report listing one stock up and two down
fails the same way, as does *"S&P has kept its 'sell' rating, while Nordea and
UBS have reaffirmed their 'buy' recommendations"*. The hardest of these is a
Seppälä sentence where revenue rose 0.2% overall while Finland fell 2.4% and
exports rose 6.2%: the gold label is positive, the model said negative, and
arriving at the right answer requires knowing that the total is the thing being
judged. These are aggregation failures rather than comprehension failures — the
model reads each clause correctly and weights them wrongly.

### Negation and polarity inversion — 2 of 20

The classic case, and the one that most cleanly separates a transformer from a
bag of words — except that here it beat the transformer too. *"Operating loss
increased to EUR 17mn from a loss of EUR 10.8 mn in 2005"* was called **positive
at 0.978** when it is plainly negative: "increased" is a positive-direction word
attached to a loss, so the polarity inverts, and the model followed the verb. The
second, *"Markets had been expecting a poor performance, and the company's stock
was up 6 percent"*, is the mirror image — "poor performance" is the foil that
did not happen, and the actual news is a 6% gain, but the model read the negative
phrase and answered negative. Only two of twenty, which is itself the finding:
fine-tuning has largely solved negation, and the residual cases are ones where
the inverting context is a *noun* ("loss") or a counterfactual rather than an
explicit "not".

### Directional vocabulary carrying no sentiment — 2 of 20

The inverse failure to the first bucket: instead of missing sentiment that is
there, the model invents sentiment that is not. *"Grimaldi has increased its
stake in Finnlines to 35.4 pct from the 30.5 pct held in June"* is a factual
ownership change, labelled neutral, read as positive at 0.984 on the strength of
"increased". Similarly, a Rautakesko sentence containing the phrase "impacting
sales growth" is an accounting-comparability note about which periods are
included in a figure, not a claim that sales grew. Both are cases where a cue
word appears in procedural rather than evaluative context.

### Hedged and forward-looking language — 2 of 20

The sentence describes an intention or expectation rather than something that
happened. *"Marimekko aims to expand its distribution network"* is labelled
neutral — a stated aim, not an outcome — and was read as positive. The more
interesting one is *"The company still expects its turnover in 2010 to slightly
increase from the level of 2009, adding that market predictability is still too
poor for trustworthy forecasts"*: gold positive, predicted negative at 0.940.
Both halves are present, a mild positive forecast and an explicit disclaimer of
it, and the model weighted the disclaimer. The annotators' convention appears to
be that a stated expectation of improvement counts as positive while a stated
aim does not, which is a fine distinction that the training data conveys only
weakly.

### Sentiment depends on whose side you are on — 2 of 20

*"The prices of stainless steel also rose in Europe"* is good news for a producer
and bad news for a buyer; the annotators called it neutral, the model called it
positive at 0.977. *"Efficiency programs totalling 100 million euros are under
way in Finnair"* is labelled positive — the investor's reading, since efficiency
programmes protect margins — while the same sentence describes cost cutting that
is bad news for staff, and the model answered neutral. There is no fact of the
matter recoverable from the text here. The label depends on an implied viewpoint
that Financial PhraseBank fixes by convention (the investor's) but never states,
and a model can only learn that convention statistically. Genuinely resolving
this class of error needs aspect-based sentiment — asking "positive *for whom*"
rather than "positive".

### Genuinely ambiguous or arguable labels — 1 of 20

Only one of the twenty looks like a label I would actually dispute. *"The
insurance division turned a EUR120m profit"* is labelled neutral; the model said
positive at 0.983, and I would have said positive too. It is a reminder that
even at the 66% agreement threshold the gold labels are human judgements with a
convention behind them — plausibly "reporting a figure is neutral, characterising
a change is not" — and some fraction of the remaining error is the model being
marked wrong for a defensible reading. It also sets a practical ceiling: the
`sentences_66agree` config exists precisely because a third of annotators
disagreed on some of these, so no model should be expected to reach 1.0.

## The one test evaluation

Run once, with `python -m eval.metrics --split test`, after every modelling
decision had been made. Nothing was changed afterwards — that is the whole point
of having held it back, and adjusting anything now would retroactively turn it
into a second validation set.

| model | macro F1 (test) | 95% CI | macro F1 (validation) | val − test | accuracy | acc − macro F1 |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.7349 | [0.6926, 0.7745] | 0.7372 | +0.0023 | 0.7896 | +0.0546 |
| numpy MLP (frozen embeddings) | 0.7792 | [0.7406, 0.8176] | 0.8292 | **+0.0500** | 0.8149 | +0.0356 |
| **DistilBERT (fine-tuned)** | **0.8917** | [0.8620, 0.9181] | 0.8875 | −0.0042 | 0.9035 | +0.0118 |

Intervals are a 2,000-sample bootstrap over the test sentences, so they describe
how much each score depends on which sentences happened to land in this split.

**The conclusions hold.** The ordering is unchanged and the headline result is if
anything slightly stronger: DistilBERT reaches 0.8917 on data no part of this
project ever saw. A paired bootstrap on the test split puts DistilBERT ahead of
the MLP by +0.1121 macro F1, 95% CI [+0.077, +0.146], in 100% of resamples —
this gap is not noise.

**But one model did not travel as well, and it is worth being straight about it.**
The baseline moved by +0.002 and DistilBERT by −0.004, both trivially inside
their intervals. The numpy MLP dropped **0.050**. Comparing two independent
632-sentence estimates, the standard error of that difference is around 0.028, so
a 0.050 gap is roughly 1.8 standard errors — suggestive, not conclusive, but more
than I would want to wave away as luck.

The likely cause is that the MLP is by far the most overfit of the three. Its
training loss reached 0.0034, meaning it had essentially memorised 2,947
sentences, and a model that has memorised its training set generalises less
predictably: its validation score is a noisier estimate of true performance than
a better-regularised model's. This is also the model whose validation loss curve
was rising steeply while its macro F1 held up, which pointed at the same thing.
DistilBERT, trained for four epochs with early checkpoint selection, was never
allowed to get anywhere near that state.

The practical lesson is the one the test-set discipline exists to teach: a
validation number is an estimate with error bars, not a measurement, and the
noisiest estimates come from the least-regularised models. Had this project
picked its production model on a validation gap of 0.05, it would have been
picking on noise.

**The accuracy/macro-F1 gap finding replicates.** +0.055, +0.036, +0.012 on test
against +0.043, +0.035, +0.018 on validation — narrowing monotonically as the
models improve, on both splits independently. DistilBERT's per-class test F1 is
0.889 negative, 0.926 neutral, 0.861 positive: the spread between best and worst
class is 0.065, tighter even than on validation.

Latency differed slightly between the two runs (0.6 / 8.5 / 39.8 ms on test
against 0.5 / 9.5 / 47.3 ms on validation). That is machine noise from an
unpinned CPU, not a property of the models; the ratios are what matter.

### What this suggests doing next

In rough order of expected value:

1. **Domain-adaptive pretraining** — continue masked-language-model pretraining
   on unlabelled financial news before fine-tuning. Aimed squarely at the largest
   bucket, where the gap is economic knowledge rather than language.
2. **Calibration** — temperature scaling fitted on validation. Cheap, and it
   makes the confidence scores the API returns actually mean something.
3. **Aspect-based sentiment** — predict sentiment towards a named entity rather
   than for the sentence as a whole, which is the only principled fix for the
   perspective bucket.
