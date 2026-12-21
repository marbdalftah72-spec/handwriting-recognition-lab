# Data format

All persisted data is JSON. Coordinates may use any scale/origin; the
y-axis should increase downwards (tablet/screen convention) to match the
built-in templates.

## Sample

```json
{
  "label": "7",
  "sample_id": "example-seven",
  "metadata": {"source": "example"},
  "strokes": [
    {"points": [
      {"x": 15.0, "y": 8.0, "t": 0.0, "pressure": 1.0},
      {"x": 85.0, "y": 8.0, "t": 1.0, "pressure": 1.0},
      {"x": 42.0, "y": 95.0, "t": 2.0, "pressure": 1.0}
    ]}
  ]
}
```

- `label` — string or `null` for unlabelled ink.
- `sample_id`, `metadata` — optional.
- Points may also be written compactly as `[x, y]` or `[x, y, t]` arrays;
  strokes may be bare arrays of points. `t` (timestamp) and `pressure`
  default to `0.0` / `1.0`.

## Dataset

```json
{
  "name": "my-digits",
  "samples": [ { "...sample..." : "..." } ]
}
```

A bare JSON array of samples is also accepted on load.

## Experiment registry

`ExperimentRegistry` stores `{"runs": [...]}` where each run has `id`,
`name`, `config`, `metrics`, `notes`, and a Unix `timestamp`.

## Validation rules

- Every sample needs at least one stroke; every stroke at least one point.
- Coordinates, timestamps, and pressures must be finite numbers;
  pressure must be ≥ 0.
- Labels must be non-empty strings of at most 64 characters.
- Malformed JSON or missing files raise `ValidationError` with the path.
