# STUDY.md — the 15 things to be able to explain

Ordered by how likely they are to come up. The first six are near-certain: they
are the ones any interviewer can ask by pointing at the README. The last few are
the ones that separate "I built this" from "I understand this".

Every number here is from this project, not from a textbook. Being able to quote
your own figures is most of the credibility.

---

### 1. Why macro F1 rather than accuracy?

Because 60% of this dataset is neutral, so a model that ignores its input and
always answers "neutral" scores **0.60 accuracy** while being useless — accuracy
is a per-sentence average, so it is dominated by the biggest class. Macro F1
averages the three per-class F1 scores *unweighted*, so the 12% negative class
counts as much as the 60% neutral one, and that same do-nothing model scores
**0.25**. I report accuracy alongside it deliberately, because the gap between
them measures how uneven a model is across classes.

*Follow-up — why not weighted F1?* It re-weights by class frequency, which
reintroduces exactly the majority-class bias macro F1 removes.

### 2. Why was the test set touched only once?

A test set estimates real-world performance honestly only while it has had no
influence on the model. If you check it repeatedly and keep whichever result
looks best, you have fitted your choices to it and the number becomes
optimistic — you have burned the one clean measurement you had. Validation is
the set you are *allowed* to overfit to, which is precisely why you keep a second
one sealed; I ran mine once, at the end, and changed nothing afterwards.

*And it paid off:* the MLP's validation score turned out to be 0.05 optimistic
(item 8), which I would never have discovered if validation had been my only
held-out data.

### 3. What is fine-tuning actually changing?

DistilBERT arrives already trained on billions of tokens of generic English by
masked language modelling, so it already knows syntax, word senses and negation.
Fine-tuning **discards the pretrained head** — that head predicts which of 30,522
vocabulary words is missing, which is not our question — attaches a fresh random
3-class classifier, and then keeps training *every* weight at a very small
learning rate so the representations reshape around financial language. That is
the difference from my Step 3 model, where the encoder was frozen and only a
small head learned on top of fixed vectors.

*Concrete evidence:* loading the checkpoint reports `vocab_projector` as
UNEXPECTED (dropped) and `classifier` as MISSING (newly random).

### 4. What are softmax and cross-entropy for?

The network's final layer emits three unbounded real numbers called logits;
**softmax** exponentiates and normalises them into three probabilities that sum
to 1, so the output is a distribution over classes rather than arbitrary scores.
**Cross-entropy** is then the loss: `-log(probability assigned to the true
class)`, which is 0 when the model is certain and right and grows without bound
as that probability approaches zero. Together they give a loss that is
differentiable, punishes confident mistakes hard, and has a famously clean
gradient — see item 5.

*Follow-up — why is the naive implementation dangerous?* `exp(z)` overflows
float32 at about z = 89, giving `inf/inf = nan`, and very negative logits
underflow to 0 so `log(0) = -inf`. The fix is the log-sum-exp trick: subtract the
row maximum first, which softmax is invariant to, so every exponential lands in
(0, 1] and the sum is at least 1.

### 5. What is backprop doing?

It is the chain rule, applied right-to-left so that shared sub-expressions get
computed once instead of repeatedly. To get the derivative of the loss with
respect to an early weight you multiply the derivatives of every step between
that weight and the loss; backprop walks backwards through the network carrying
that running product, so all 49,667 gradients in my numpy model cost about one
forward pass in total.

*Be ready to derive the first step:* with `p = softmax(z)` and one-hot target
`t`, the softmax Jacobian's `p_k` cancels the `1/p_k` from the log and everything
collapses to **`dL/dz = p - t`**, predicted minus true. That is why softmax is
folded into the loss rather than applied in the forward pass.

*Then it is mechanical:* `dW2 = A1.T @ dZ2`, `dA1 = dZ2 @ W2.T`, then
elementwise `* (Z1 > 0)` through the ReLU because its Jacobian is diagonal, then
`dW1 = X.T @ dZ1`.

### 6. What is an attention mask?

Batches have to be rectangular, so short sentences are padded with `[PAD]`
tokens; the attention mask is a 0/1 tensor marking which positions are real. It
is needed because self-attention lets every position attend to every other one,
so without it the model would attend to padding and a sentence's prediction
would change depending on **what else happened to share its batch**. It works by
adding a large negative number to the attention scores at masked positions before
the softmax, driving their weight to effectively zero.

### 7. Why is the learning rate so small — 2e-5?

Because we are starting from weights that are already good, so the job is to
nudge them, not to search. A from-scratch rate around 1e-3 would drag the
pretrained encoder far enough to cause **catastrophic forgetting** — destroying
the general language understanding that is most of the model's value before the
task is learned — and would plausibly end up worse than the frozen-embedding MLP.
The same logic drives linear warmup over the first 10% of steps: the classifier
head starts random, so its early gradients are large and badly aimed, and I do
not want those hitting the encoder at full step size.

*Contrast worth quoting:* my numpy MLP used lr 0.1 and 60 epochs, because it
started from random and had to learn everything. DistilBERT used 2e-5 and 4
epochs.

### 8. What did overfitting look like in my curves?

In the numpy MLP, textbook: training loss fell to **0.0034** — essentially
memorising 2,947 sentences — while validation loss bottomed out at epoch 10 and
then climbed steadily to 0.67. But the subtlety is that **validation macro F1
kept improving** to 0.829 the whole time, so loss and metric moved in opposite
directions. That is not a contradiction: cross-entropy punishes *confidence*, so
a model becoming grossly overconfident on the few it gets wrong wrecks the loss
while its argmax decisions stay fine.

*The consequence showed up on test.* The MLP was the only model whose score
dropped between validation and test (0.829 → 0.779, about 1.8 standard errors),
which is what a heavily overfit model does: it generalises less predictably, so
its validation estimate is noisier. DistilBERT, trained 4 epochs with best-epoch
selection, moved by 0.004.

### 9. Why do ~3,000 examples suffice, when training from scratch needs millions?

Because the parameters are not being learned from those 3,000 examples, they are
being *adjusted*. From scratch you must learn English itself — what a word is,
how word order works, what negation does — before you can learn sentiment;
fine-tuning starts from a model that already knows all of that, and the only new
thing is a simple mapping from sentence meaning to three labels. The evidence is
in the epoch numbers: **after one epoch DistilBERT was already at 0.833 macro
F1**, better than my frozen-embedding MLP ever reached in 60.

### 10. Why deduplicate before splitting?

Because if the same sentence lands in both train and test, the model has
memorised the answer and I then score it as successful generalisation — that is
label leakage, and it inflates every number with no error and no warning.
Deduplicating *after* splitting does not fix it, it just tidies up around it, so
order matters. In my case it was **6 rows out of 4,217**, so the practical effect
was negligible — but I measured that rather than assumed it, and the 50%-agreement
config has considerably more repetition.

*Detail worth mentioning:* I dedupe on a normalised key (lowercased, whitespace
collapsed), because two sentences differing only in capitalisation are the same
sentence for leakage purposes.

### 11. What does stratification do, and why did it matter here?

It samples within each label group separately instead of shuffling everything
together, so each split carries the same class proportions as the whole dataset —
mine came out within 0.1% on every class. It matters most for the rare class:
negative has only 514 sentences, so about 77 per held-out split, and random
variation on a base that small is enough to make per-class F1 wobble between
runs. Combined with a fixed seed and committing the split files to git, it means
every number in the project is reproducible byte-for-byte.

*Be ready for the arithmetic:* `train_test_split` only cuts in two, so 70/15/15
takes two calls, and the second must ask for `0.15 / 0.85 = 0.1765` of what
remains. Passing 0.15 there silently gives a 12.75% validation set.

### 12. Why write a gradient check, if a wrong gradient would break training anyway?

It usually would not, and that is exactly the danger. A wrong derivative still
points roughly downhill, so the loss still falls and the run looks healthy — you
just get a worse model with no indication why. My check perturbs each weight by
epsilon and compares the finite difference to the analytical gradient; they agree
to **~1e-9**, against the 1e-6 the spec asked for.

*Two details that matter.* I use **central** differences
`(L(w+ε) − L(w−ε)) / 2ε` rather than one-sided, because the second-order error
terms cancel and accuracy goes from O(ε) to O(ε²) — that is what makes the
tolerance tight enough to catch subtle bugs. And I compare *relative* error,
since gradient magnitudes vary by orders of magnitude across layers.

*Why not train this way?* Two forward passes per parameter — about 99,000 for one
gradient step here — versus one backward pass. That gap is the reason backprop
exists.

### 13. What does TF-IDF throw away, and where does that put the ceiling?

Word order beyond adjacent bigrams, and any notion that two words might mean
similar things — "profit" and "earnings" are as unrelated to it as "profit" and
"kangaroo", since every term is its own orthogonal dimension. You can see the
consequences directly in its learned weights: it put `no` and `not` on the
**neutral** class, and `profit` on the **negative** class, purely because of what
those words co-occur with in this corpus. Moving to sentence embeddings bought
+0.092 macro F1 with a barely more powerful classifier, which says almost the
entire gain came from the representation rather than the model.

### 14. How did you handle the class imbalance, and where were you inconsistent?

The baseline uses `class_weight='balanced'`, which re-weights each class in the
loss by roughly its inverse frequency so the 514 negatives carry the same total
influence as the 2,529 neutrals; without it the cheapest way to cut the loss is
to drift towards neutral. The numpy MLP uses **plain unweighted cross-entropy**,
because that is what the brief specified — and you can see the asymmetry in the
confusion matrices: the baseline over-predicts sentiment (47 neutrals pushed to
positive) while the MLP swallows positives into neutral (29 of them).

*The honest framing:* that is a real inconsistency between two rows of my results
table, I know why it is there, and adding class weights to the MLP would be the
first thing I would change.

### 15. What did the error analysis actually find, and what would you do about it?

Not what I expected. Negation was only **2 of the 20 worst errors** — fine-tuning
largely solved it — and the biggest bucket, **7 of 20**, was sentences carrying
real sentiment with no sentiment word in them, where the label needs world
knowledge ("the contracts of 96 employees will be ended" is bad news). That is a
knowledge gap, not a language gap, which is why my first proposed fix is
domain-adaptive pretraining on unlabelled financial news rather than a bigger
model.

*The other finding:* all twenty of the worst errors were made at **≥0.92
confidence**, seven above 0.98. The model is badly calibrated, so anything
downstream that thresholds on the confidence score would be misled — temperature
scaling fitted on validation is the cheap fix.

---

## Numbers to have at your fingertips

| | |
|---|---|
| Dataset | Financial PhraseBank, `sentences_66agree`, 4,217 → **4,211** after dedup |
| Split | stratified 70/15/15, seed 42 → 2,947 / 632 / 632 |
| Class balance | 12.2% negative, 60.1% neutral, 27.7% positive |
| Always-neutral | 0.60 accuracy, **0.25 macro F1** |
| Validation macro F1 | 0.7372 → 0.8292 → **0.8875** |
| Test macro F1 | 0.7349 → 0.7792 → **0.8917** |
| Latency per sentence | 0.5 ms → 9.5 ms → 47.3 ms (**~95×**) |
| Errors on validation | 139 → 86 → **60** of 632 |
| Gradient check | agrees to ~1e-9 |
| MLP | 384 → 128 → 3, 49,667 parameters, lr 0.1, momentum 0.9, 60 epochs |
| DistilBERT | 66M parameters, AdamW lr 2e-5, batch 16, 4 epochs, 10% warmup, best epoch 3 |

## Three questions to have a real answer for

**"What would you do if the fine-tuned model hadn't beaten the baseline?"** —
First check it was a fair fight: was the learning rate too high and the encoder
catastrophically forgetting, did I select the checkpoint properly, is the
baseline accidentally strong because the task is lexical. If the result held up,
that *is* the finding, and it would say the task is solvable by vocabulary alone
— which for short formulaic financial sentences is entirely plausible. I would
ship the baseline: 95× faster, a few hundred KB, and fully interpretable.

**"How would you handle a fourth class with only 50 examples?"** — 50 examples
will not support a reliable per-class F1 estimate, so first I would say so out
loud and report that class's number with an interval. Practically: keep
`class_weight='balanced'` or equivalent, stratify so those 50 are split
proportionally, and expect the transformer to cope far better than the baseline
because it can generalise from pretrained representations rather than needing to
see the vocabulary. If it still failed, I would consider merging it into a
related class, or treating it as anomaly detection rather than a fourth
classification head.

**"Why did DistilBERT beat TF-IDF?"** — Three things TF-IDF cannot do:
representations where "profit" and "earnings" are near each other, so it
generalises across vocabulary it has not seen in that exact form; contextual
representations, where a word's meaning depends on its neighbours, which is what
handles "loss" flipping the polarity of "increased"; and pretrained knowledge
from billions of tokens, so 2,947 labelled examples only have to teach the
mapping to three labels. The measured result is +0.157 macro F1 on test, and most
of it was earned on the rare classes — negative F1 went 0.650 → 0.889.
