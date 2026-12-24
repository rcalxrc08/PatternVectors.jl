# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request (D-014), and the script of the table of the README and of the docs.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE`: every pattern against the dense vector, three element types (Float16, Float64, duals), functions and gradients (Zygote, Mooncake). Keep it small: the comment of a pull request cannot exceed 65,536 characters |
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
- The dense benchmarks are the control: their ratio should be 1. Numbers written down come from an idle machine.

## Outputs

The comment of the pull request; the table of the README and of `docs/src/performance.md` when a number changes, both together.
