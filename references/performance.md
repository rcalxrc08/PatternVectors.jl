# Performance

_Where the measured numbers live and how to measure._ (Layer 3 reference; `benchmark/` updates
the numbers.)

| Numbers | Where | Conditions |
|:--|:--|:--|
| Dense vs PatternVector, forward and gradients (Zygote, Mooncake, Enzyme), n = 10^5 | `docs/src/performance.md`, README "Performance", chart data in `docs/figures.jl` | Julia 1.13, Intel i7-8550U, single thread; regenerated 2026-11-02 at about 16% load (every column ~40% slower than the previous table: compare within the table) |
| Cotangent of `sum`: package rule vs Zygote's, vs FillArrays | `docs/src/ad.md` | n = 10^6, Zygote 0.7.18 |
| Mooncake rule versions, fused vs eager, CPU and GPU | `mooncake.md` | 2026-10-29 to 2026-11-01, MX150 for the GPU |
| `dot_rrule` | `autodiff.md` | n = 10^6 |
| The suite, this branch against main | the comment of each pull request (`Benchmark.yml`, AirspeedVelocity.jl, D-014) | one process per version on a shared runner: a ratio beyond 20% is measured again |

How to measure:

- Timings vary by up to 2x between processes while other Julia processes run: compare variants in one process,
  interleaved, or in fresh processes on an idle machine.
- Even on an idle machine the medians of a whole process can shift: on 2026-12-12 (0.1.12 against 0.1.13, the suite in
  three alternating fresh processes per version) the medians of the dense controls were 12 μs in some processes and
  45 μs in others, for either version, with the same minima. Compare the minima over the runs there, with the dense
  benchmarks as the control (their ratio should be 1).
- Hand-written `f` hide boxing: real expressions go through `Broadcast.flatten` closures, so compare with those.
- On `sum(sin.(w .* x) .* exp.(w))` Mooncake is behind Zygote and Enzyme: the fused expression is recomputed per
  argument (`mooncake.md`, "Trade-off").

## Float32 against Float64

Every operation is faster in `Float32`, except `exp.(p)` and `sum(p)` of a pattern alone (ratios 1.0 to 1.2, #48). Their whole work is one to four scalar operations, 1 to 20 ns whatever `n`
is: Base's scalar `exp` takes as long in the two types, and so do a few products and additions. Where the time depends on `n` (`p .* x`, `dot(p, x)`, `sum(exp.(p) .* x)` and
their gradients) the ratios are 0.40 to 0.95 in 47 cases (2026-12-31, Xeon with AVX-512, Julia 1.13.4).
