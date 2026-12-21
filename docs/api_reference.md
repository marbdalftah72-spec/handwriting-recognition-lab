# API reference

## `HandwritingLab(config=None, lexicon_words=None)`

| Method | Returns |
|---|---|
| `labels()` | 36 template labels |
| `template_sample(label)` | `Sample` built from a template |
| `recognize(sample, method="template"\|"dtw"\|"centroid"\|"knn")` | `Prediction` |
| `recognize_word(sample)` | dict: characters, raw, decoded, segments, alternatives |
| `train(dataset, method="centroid"\|"knn")` | self (for chaining) |
| `generate_dataset(labels=None, per_class=5, seed=None)` | `Dataset` |
| `generate_word(word, seed=None)` | `Sample` |
| `preprocess(sample)` | cleaned + normalised `Sample` |
| `features(sample)` | dict with `vector` and `structural` |
| `dataset_stats(dataset)` | stats dict |
| `save_dataset` / `load_dataset` / `load_sample` | persistence |
| `correct_word(word)`, `suggest(word)`, `correct_sentence(text)` | lexicon layer |
| `evaluate(dataset, method="template"\|"dtw")` | evaluation dict |
| `experiment(dataset, method)` | train/test experiment dict |
| `compare(dataset)` | per-method results + `best_method` |
| `report(evaluation, fmt="markdown"\|"html"\|"json")` | rendered report string |
| `ascii(sample)`, `svg(sample)` | renderings |
| `health()` | status/config/lexicon summary |

## Core types (`handwriting_lab.models`)

- `Point(x, y, t=0.0, pressure=1.0)` — frozen, validated, `distance_to`.
- `Stroke(points)` — `Stroke.from_coords([(x, y), ...])`, `.length`.
- `Sample(strokes, label=None, sample_id="", metadata={})` — `.points`,
  `.point_count`, `.stroke_count`, JSON round-trip via `to_dict/from_dict`.
- `Prediction(label, score, confidence, alternatives, method)` — score is
  distance-like (lower better); confidence is 0..1 (higher better).
- `Dataset(samples, name)` — `.labels`, `.label_counts()`, `.by_label()`.

## Module functions (selected)

- `geometry`: `bounding_box`, `resample_points`, `resample_sample`,
  `normalize_sample`, `simplify_points`, `direction_histogram`,
  `mean_curvature`, `euclidean`.
- `preprocessing`: `smooth_points`, `remove_duplicates`, `remove_spikes`,
  `clean_sample`, `estimate_slant`, `deskew_sample`, `preprocess`.
- `features`: `structural_features`, `grid_features`, `resampled_vector`,
  `feature_vector`, `feature_dimension`, `crossing_counts`, `speed_profile`.
- `recognizer`: `TemplateRecognizer`, `DTWRecognizer`, `dtw_distance`.
- `classifier`: `CentroidClassifier`, `KNNClassifier`, `EnsembleClassifier`
  (all with `.fit(samples)` where trainable and `.predict(sample)`).
- `segmentation`: `segment_strokes`, `segment_by_projection`,
  `merge_samples`, `word_sample`.
- `language`: `levenshtein`, `edit_operations`, `Lexicon`, `decode_word`.
- `augmentation`: `translate`, `scale`, `rotate`, `jitter`, `dropout`,
  `shear`, `augment`, `augment_dataset`.
- `dataset`: `train_test_split`, `kfold`, `balance`, `filter_labels`,
  `shuffled`, `dataset_stats`.
- `evaluation`: `accuracy`, `confusion_matrix`, `per_class_metrics`,
  `macro_f1`, `character_error_rate`, `word_error_rate`,
  `evaluate_predictor`, `cross_validate`, `top_k_accuracy`.
- `persistence`: `atomic_write_json`, `read_json`, `save/load_dataset`,
  `save/load_sample`, `JsonStore`, `ExperimentRegistry`.
- `reporting`: `evaluation_markdown/html/json`, `dataset_markdown`,
  `experiment_markdown`.
- `visualization`: `ascii_render`, `svg_render`, `confusion_ascii`.
- `experiments`: `build_predictor`, `run_experiment`, `compare_methods`,
  `run_cross_validation`, `demo_experiment`, `METHODS`.
- `config.LabConfig`: `resample_points`, `smooth_window`, `top_k`, `knn_k`,
  `segment_gap_ratio`, `lexicon_max_distance`, `beam_width`, `seed`;
  validated, with `to_dict/from_dict`.

All validation failures raise `handwriting_lab.ValidationError`
(a `ValueError` subclass) naming the offending field.
