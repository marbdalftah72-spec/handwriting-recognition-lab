# Algorithms

## Normalisation and resampling

Every comparison starts by mapping a sample into a unit box, preserving
aspect ratio and centring the shorter axis (`geometry.normalize_sample`).
Strokes are then resampled to a fixed number of equidistant points
(`resample_sample`): points are allocated to strokes in proportion to
stroke length (minimum 2 per stroke) so short strokes such as cross-bars
survive, then thinned evenly to exactly N points. The flattened (x, y)
sequence is the template-matching vector.

## Template matching

`TemplateRecognizer` stores one resampled vector per template (or several
per label) and predicts the label of the nearest vector by Euclidean
distance. Confidence is derived from the margin between the best and
second-best distances: `1 - best/second`, clamped to [0, 1].

`DTWRecognizer` instead computes classic Dynamic Time Warping between the
normalised point sequences, which tolerates local speed differences along
the stroke. DTW is O(n·m) per template and noticeably slower; it is a
teaching/comparison method here, not the default.

## Trainable classifiers

- **Centroid** — class means over the full feature vector (resampled
  points + 4×4 grid occupancy + 8-bin direction histogram + structural
  features); prediction is the nearest centroid.
- **k-NN** — distance-weighted voting among the k nearest training
  vectors; confidence is the winner's share of total vote weight.
- **Ensemble** — confidence-weighted majority vote over member predictors.

## Segmentation

Strokes are sorted by left edge and grouped: a stroke joins the current
character while the horizontal gap from the group's right edge stays below
`gap_ratio × median stroke width`; a larger gap starts a new character.
Original pen order is restored inside each group because the recognisers
are stroke-order sensitive. `segment_by_projection` offers a fixed
minimum-gap variant.

## Language layer

`levenshtein` computes edit distance with a full DP table;
`edit_operations` backtraces it into match/substitute/insert/delete steps.
`Lexicon.correct` returns the nearest lexicon word within a distance
budget. `decode_word` beam-searches per-position character candidates
(summed distance scores), with a bonus for complete words found in the
lexicon — this is how a raw `HELL0` can decode to `HELLO`.

## Synthetic data and augmentation

Templates are perturbed with bounded rotation (±6°), anisotropic scaling
(±12%), shear, translation, and Gaussian point jitter, all from a seeded
`random.Random`. The same transform family powers `augment_dataset` for
training-set expansion.

## Evaluation

Accuracy, per-class precision/recall/F1, macro-F1, confusion matrix,
top-k accuracy, character/word error rate (edit distance over characters /
word units), stratified train/test split, and k-fold cross-validation.
Experiments (`experiments.run_experiment`, `compare_methods`) wire these
together with timing and full per-class detail.
