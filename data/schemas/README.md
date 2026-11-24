# Metric schemas

Each file describes one synthetic service. The file name (without `.yaml`)
must equal `name`. Every schema is loaded into its own isolated Prometheus
TSDB, so metric names may repeat across schemas.

Only `name`, `description`, and each metric's `name`, `type`, `help`, `unit`,
`labels`, `buckets` and `quantiles` are shown to models (via
`Schema.render()`). `series`, `sample` and `events` only shape the sample data.

## Metric keys

| Key | Meaning |
|---|---|
| `name` | Prometheus metric name. Counters end in `_total`, info metrics in `_info`. |
| `type` | `counter`, `gauge`, `histogram`, `summary` or `info`. |
| `help`, `unit` | Shown in the prompt. `seconds`/`bytes` units must appear in the name. |
| `labels` | Label name -> list of values that occur in the data. |
| `buckets` | Histogram upper bounds (`+Inf` is added automatically). |
| `quantiles` | Summary quantiles. |
| `series` | Optional explicit label combinations. Each entry fixes some labels; labels it omits are crossed with all their values. Without it, every combination exists. |
| `sample` | Data-generation parameters, below. |

## `sample` parameters

| Key | Applies to | Meaning |
|---|---|---|
| `rate` | counter, histogram, summary | Base events per second per series. |
| `median`, `sigma` | histogram, summary | Log-normal observation distribution. |
| `kind` | gauge | `walk` (default, mean-reverting), `ratio` (walk clipped to 0–1), `constant`, `timestamp` (last-success time). |
| `base` | gauge | Level for `walk`/`ratio`/`constant`. |
| `trend` | gauge | Fractional change per hour (e.g. `-0.04` for a filling disk). |
| `interval` | timestamp gauge | Seconds between successful runs. |
| `weights` | all | Per-label multipliers, one per label value. Labels without weights get uneven 1/(i+1)^0.8 traffic, except for `constant` and `timestamp` gauges. |
| `jitter` | all but constant | Per-series random scale (log-normal sigma, default 0.15). |
| `modulate` | all | `false` disables the shared 4-hour traffic wave. |
| `integer` | counter, gauge | Round values (default: true unless the unit is seconds/ratio or missing). |
| `max` | gauge | Upper clip. |
| `sum_over` | counter | Label whose series' rates always add up to `rate` (e.g. CPU `mode`: one CPU-second per second). |

## `events`

Times are offsets from the window start (`2h37m`), multiples of 15s.
`match` selects series by label subset; `metrics` optionally limits it to
named metrics.

| Kind | Fields | Effect |
|---|---|---|
| `restart` | `at` | Counters (and histogram/summary `_sum`, `_count`, buckets) reset to 0. |
| `appear` | `at` | Series have no samples before `at`. |
| `disappear` | `at` | Series have no samples from `at` (goes stale). |
| `incident` | `start`, `end`, `factor` | Multiplies counter rates, gauge levels, or histogram/summary latency. `factor: 0` marks an `_up` gauge as down or freezes a timestamp gauge. |
