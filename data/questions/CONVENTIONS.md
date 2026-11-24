# Question conventions

Gold queries resolve vague wording with these defaults. The same rules are
given to every model in the prompt, so a question never depends on a hidden
choice.

| Wording | Default |
|---|---|
| "right now", "current", "per second" with no window | instant query; `rate`/`irate`-style functions use a `[5m]` window |
| "how many ... in the last X" | `increase(...[X])`, summed as the question implies |
| "latency" or "slow" with no percentile | p95 from `histogram_quantile(0.95, ...)` over `[5m]` |
| percentile on a summary metric | select the precomputed `quantile` series; never `histogram_quantile` |
| "average duration/latency" | `rate(..._sum[5m]) / rate(..._count[5m])` |
| "error" for HTTP | status `5xx` (`status=~"5.."`) |
| "error rate" | for HTTP requests, the fraction of requests with a 5xx status; for an errors counter (e.g. `errors_total`), errors per second |
| "<event> rate" (e.g. "retry rate", "restart rate", "5xx rate") | events per second, from `rate(...)` |
| "ratio", "share", "fraction" | a fraction from 0 to 1; multiply by 100 only if "percent"/"percentage" is asked |
| "per X" / "by X" / "for each X" | if the metric already has exactly one series per X, return those series as they are (keep their labels); otherwise aggregate `by (X)` exactly, with no other labels |
| "which X ..." / "any X ..." with a condition | filter the per-X series (e.g. `... > 0.02`); don't collapse them into one value |
| no grouping mentioned | a single aggregated value across the service |
| "top N", "highest", "most" | `topk(N, ...)`; "which one" means `topk(1, ...)` |
| "peak/max over the last X" of a rate | subquery `max_over_time((...)[X:1m])` |
| "compared to X ago" | the same expression with `offset X` |
