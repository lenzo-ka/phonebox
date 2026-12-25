# Joint-unit language modeling

Phonebox's n:m model learns letter/phone units with EM alignment, then counts
sequences of those units on Viterbi training paths. One-best prediction maximizes the
complete unit-LM sequence score, including the end marker. Alignment unit
probabilities supply candidate support, without another probability factor.

`MultigramLM(order=...)`, `MultigramG2P(lm_order=...)`, the public
`train_multigram` API and `phonebox train-multigram --lm-order` accept orders
1–8. Order counts the current unit: order 8 can condition on seven preceding
joint units. This differs from a letter span, a phone span, or a CART context
window. Increasing order enables controlled development-set comparisons; it
does not establish that order explains differences from other G2P systems.

## Counts and smoothing

Training stores sparse n-grams only through the requested order. Context totals
are derived from outgoing counts, rather than serialized independently. The
fixed prediction events are observed units, declared alignment units (including
silent-phone units absent from Viterbi paths), and EOS. SOS is a single initial
context marker and is never predicted. Unknown prediction units are rejected.

For an observed context, add-k smoothing uses `(count + k) / (context total +
k * number of events)`. An unseen context backs off to its shorter suffix.
The default remains `k=0.1`; extending the order does not change this smoothing
method. In particular, this is not modified Kneser–Ney smoothing. Each event
probability and the EOS probability use the same normalized event support.
Extreme finite positive `k` values use log-domain arithmetic when a direct
probability would overflow or underflow. Scores remain finite even when their
exponentiated probabilities are too small for a floating-point number; smoothing
values are not clamped and the saved count format is unchanged.

Higher orders increase the number and size of sparse count keys. Memory grows
with the distinct observed n-grams, not with a fully enumerated vocabulary
power, but sparse storage does not make a large training corpus free of cost.

## Search and reproducibility

The decoder retains histories of up to `order - 1` units at each input position.
Different segmentations and phone choices can create many histories as order
increases. `decode_beam=0` (CLI `--decode-beam 0`) preserves exact search and
remains the default. A positive integer expands only the best-scoring histories
per position; this is approximate search and can discard the globally best
pronunciation. The beam controls expanded histories, not a hard bound on all
resident candidate states or total process memory. No beam is enabled silently.

For example, train with `lm_order=8, decode_beam=64` in the API, or add
`--lm-order 8 --decode-beam 64` to `phonebox train-multigram`. Select settings on
fixed development data, preserve the chosen order and beam in exported model
metadata, and evaluate test data only after freezing the configuration.

Model version 7 / LM count format 3 serializes the requested sparse levels,
validates event/context counts on load, and retains the `unit-lm-with-eos`
objective. Earlier model layouts require retraining; see
[release migration](RELEASING.md#multigram-scoring-artifacts). Historical reports
and models keep their original source, order and search settings; adding this
capability does not rewrite their measurements.

## Score a supplied pronunciation

```python
from phonebox import MultigramG2P

model = MultigramG2P.load("model.g2p")
phones = ["R", "IY1", "D"]
result = model.score_pronunciation_details("read", phones)
print(result.supported, result.probability, result.log_probability)
print(result.joint_log_probability, result.spelling_log_probability)
print(result.best_path, result.best_log_probability)
probability = model.score_pronunciation("read", phones, method="product")
```

The joint probability sums every segmentation consuming exactly the cooked
spelling and supplied phones. Each path includes the LM end transition.
`model.joint_score(word, phones)` returns just this log sum, the best single
path's joint log probability and its alignment as ordered pairs of letter and
phone tuples. A silent unit has an empty phone tuple. The alignment retains
the model's internal units. Public phone comparisons expand joined tokens.
Scoring ignores dictionary exceptions and uses the model's spelling and stress
preprocessing. New exports record `remove_stress`. Older exports without that
field preserve stress, so supply already stripped phones if training removed it.

`score_pronunciation_details` returns a `MultigramScore` with those fields plus
the spelling log probability and the usual `PronunciationScore` fields.
Subtracting the spelling log probability from the joint log probability gives
`log_probability`, the natural log of the conditional probability. The default
`score` is its exponential after division by the number of cooked letters.
`method="product"` returns the full conditional probability. A missing path
has `supported=False`, zero probability and null joint, best and conditional
logs. A supported probability can underflow to zero while retaining finite logs.

The joint forward pass tracks letter offset, phone offset and the last
`order - 1` unit IDs. The spelling pass drops the phone offset and sums every
matching unit, including silent ones. With L letters, H histories per offset
and U matching units, the marginal takes O(L H U) LM calls and O(L H) states.
A target of P phones adds at most a factor of P + 1 to these bounds for the
joint pass. For batches, `model.prepare_scorer()` builds the unit index once
and reuses the spelling pass for adjacent variants. Keep the model fixed while
using this scorer with `score_entries` or `review_lexicon`.

Scoring defaults to exact inference regardless of the saved one-best beam.
The bigram state needs just one previous unit. Longer histories can grow
exponentially with order. Above order 2, an exact forward layer exceeding
100,000 states raises `ValueError`. To request approximate conditional scores,
pass a positive `beam` to the scoring methods or `prepare_scorer`, or use
`--score-beam` on the CLI. Each spelling offset expands the histories with the
largest forward masses. Both sums use the same retained histories, so a
discarded path can leave a pronunciation unsupported in this approximation.
The detailed result sets `approximate=True`. The separate `joint_score` method
always requests the exact joint calculation.

## N-best pronunciations

```python
for item in model.pronounce_nbest("read", n=5):
    print(item.phones, item.joint_log_probability, item.log_probability)
    print(item.search_approximate, item.approximate)
```

`pronounce` selects one best alignment. A different phone string can have
greater total mass across several alignments. `pronounce_nbest` merges identical
phone prefixes per history, then merges complete strings across final histories
with EOS included. It returns up to `n` distinct strings in descending conditional
probability. Like supplied-string scoring, it excludes dictionary exceptions.

Search expands at most `max(32, n)` distinct prefixes per history and position.
If this discards prefixes, `search_approximate=True` indicates that a more
probable string might be missing. The forward pass rescores each finalist
without the prefix cap. These probabilities are exact unless an explicit
positive `beam` is used, which sets both approximation flags.

`phonebox pronounce read -m model.g2p --nbest 5` prints the word, phones and
conditional probability, with approximation diagnostics on standard error.
Per-phone confidence remains unavailable for multigram models.

## Repeated prediction

Prepare a reusable snapshot when predicting many words from one trained model:

```python
from phonebox import MultigramG2P

model = MultigramG2P.load("model.g2p")
predictor = model.prepare_predictor()
pronunciations = [predictor.pronounce(word) for word in words]
```

`MultigramPredictor.pronounce_letters(letters, word=...)` accepts already cooked
letter tokens, like the model method. The snapshot preserves the language model,
ordered candidate units, preprocessing, exception lookup, and decoding beam.
Later changes or retraining of `model` do not change existing predictors; call
`prepare_predictor()` again to refresh. Returned phone lists can be modified
without changing the snapshot.

Preparation copies the model's inference state once and builds the candidate
index and encoded unit IDs once. It costs additional time and memory that grow
with model size, which can be amortized over a batch; single-word model methods
continue to use current model state. The pronunciation CLI and the two-way
comparison evaluator prepare once and reuse the result for their input stream.
Preparation and prediction should be measured separately when reporting speed.
The public `joint_decode` function remains available for direct mutable inputs.

For callers already holding encoded unit IDs, `MultigramLM.log_prob_unit_id`
uses the same probability calculation and vocabulary validation as `log_prob`,
without encoding the unit again.
