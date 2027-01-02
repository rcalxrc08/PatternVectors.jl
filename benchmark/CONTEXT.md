# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request (D-014), and the script of the table of the README and of the docs.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE`, 50 rows: every pattern alone, in a broadcast with an array and in `dot`; the `Int8` weights of a quadrature with real, `Float32`, complex and dual arrays; gradients with Zygote, Mooncake and ReverseDiff |
| `docs_tables.jl` | prints the table of the README "Performance" and of `docs/src/performance.md`: dense against PatternVector, forward and gradients (Zygote, Mooncake, Enzyme), n = 10^3 and 10^5; the numbers of the figure are copied in `docs/figures.jl` |
| `Project.toml` | the environment of both |
| `references/performance.md` | the last measured numbers and how to measure |

## Process

- **On a pull request** (`.github/workflows/Benchmark.yml`, the same file in every package of the author) AirspeedVelocity runs the suite of the branch
  on main and on the branch, one process each, and keeps one comment. The ratio is main over the branch: above one, the branch is faster. Against any other version, by hand:
  `gh workflow run Benchmark.yml --ref <branch> -f base=v0.1.17`, tables in the summary of the job.
- **A ratio beyond 20%** is measured again before it is believed: a version is one process on a shared runner, and processes differ by up to a third on
  the same code (rcalxrc08/FinancialFFT.jl#162). A wide ± is noise by itself (2.01 ± 2.7 on the same code, FinancialClosedForms.jl#13). Locally `ab_bench.py` of the kaimon-workflow tools runs the same suite, or a part of it, on
  two versions in alternating fresh processes.
- On a breaking release keep the previous version in the package's own `[compat]` of `Project.toml` here: AirspeedVelocity installs both versions in it.
- **A row has a reason** (D-016): it measures a path of the package that no other row measures, or a use in a package that depends on this one. At least some
  microseconds, but for the rows that show that a pattern alone does not grow with its length; at most some MB a call, or the garbage collector decides the time. A new row
  replaces one that always moved with another: `bench_history.py` of the kaimon-workflow tools reads the comments of the past pull requests.
- The two rows `array, control` are dense vectors: their ratio should be 1. Numbers written down come from an idle machine.

## Outputs

The comment of the pull request; the table of the README and of `docs/src/performance.md` when a number changes, both together.
