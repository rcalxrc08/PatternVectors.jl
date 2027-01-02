# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth for tasks, this file is
the index an agent reads first._ Updated: 2027-01-02

## Current focus

The benchmark suite has 50 rows in place of 266 (2027-01-02, D-016): a row for each path and for each use in the packages that depend on this one.

Documentation redesigned (2027-01-01, #50): the home page says when the package is not useful too. The choices are in `references/docs_design.md`. `exp` and `sum` of a pattern alone are not faster in `Float32`, a few values being computed only: a note says so (#49, closes #48).

Unreleased (2026-12-28), D-015: Julia 1.10 dropped (the author's choice, 2026-12-27), and with it `src/02_broadcast/flatten.jl`; the compat floor is 1.11, CI runs Julia 1.

Benchmarks on AirspeedVelocity.jl (2026-12-24, D-014): a comment on every pull request compares the suite with main, the same workflow in every
package of the author; the script of the README table is `benchmark/docs_tables.jl`.

#40 (2026-12-22, PR #43, released in 0.1.17, D-013): the tests go through the public API only; the audit found no dead code, and the uncovered lines
are listed in `references/testing.md`. It found that ReverseDiff failed on a tracked scalar with a PatternVector and
nothing dense (`sum(pv .* y[1])`): fixed by `IndexStyle` = `IndexLinear()`. Checked on
2026-12-23: `test/cuda_tests.jl` 85/85 (MX150), `test/reactant/runtests.jl` 75/75, no slowdown.

#39 (2026-12-22, PR #42, released in 0.1.16, D-012): on Julia 1.10 the flat function of a nested mixed broadcast was not inferred;
`flatten_broadcast` is the Julia 1.11 construction there. FinancialFFT.jl#137 (Lewis, Carr-Madan-Lewis and the COS density
on 1.10, up to 17x faster) requires it.

#33 (2026-12-17, branch `mooncake-frule-33`): AD backends on PatternVectors gradients, CPU and CUDA. Every backend
works on the CPU; on CUDA the failures are upstream (Enzyme.jl #3451/#3875 reverse with a float constant, #4094
forward; ForwardDiff.jl#759 for a `CuArray` input; ReverseDiff.jl#44) except Mooncake forward mode with a
PatternVector in a device broadcast, fixed on the branch by a forward rule of `materialize_mixture` (D-011): the
matrix passes on CPU and CUDA, the Mooncake tests 96/96. `dot` in forward mode failed on the device too: a forward rule on `pattern_dot`
(bilinear).

#31 (2026-12-15, PR #32, released in 0.1.14 on 2026-12-16): `//` joins `ScalarArithmetic`, so a Rational literal in a mixed
broadcast (`@. w * exp(-x) / (1 // 4 + x^2)`) is built once instead of once per element: 126 against 29 μs on 2001
elements, values unchanged (12 number types, six AD back-ends, the GPU). Against `main`: CPU values 19-44x and Enzyme reverse
2-2.7x faster, GPU values 3x (2^20 elements) and Enzyme reverse 5.5x, Zygote unchanged (numbers on PR #32). Found by
FinancialFFT.jl#111 (its GPU Lewis smile path, `lewis.jl:162-163`).

#28 (2026-12-09, D-010, released in 0.1.13 on 2026-12-12): `materialize_mixture` specialized on `f` and its
arguments; a mixed broadcast saves 5 allocations and about 1.4 μs of dynamic dispatch. Against 0.1.12 on the benchmark
suite (minima of three alternating fresh processes per version, same manifest): the package benchmarks 5% faster in
geometric mean, mixed broadcasts up to 21% and Zygote gradients of `sum(sin.(p) .* x)` 7 to 18% faster, none slower
beyond the run-to-run spread, no benchmark with more allocations; the dense controls 1.02.

Docs (2026-12-08, merged into `main`): `usage.md` "Quadrature weights" derives the Newton–Cotes weights, their panel and
composite errors with Symbolics (`docs/formulas.jl`) and checks that the composite weights are the patterns of the page;
a build-time table shows the orders 2 and 4.

#27 (2026-12-06, released in 0.1.12): a float range in a mixed broadcast failed under Mooncake
(`copy(::TwicePrecision)`, order-dependent); fixed by the `mixture_arg` hook, which the Mooncake extension overlays to
collect the range. Next: drop VibratoMonteCarlo's workaround (`init_lrm_vec` of Analytic collects its nodes) and require
0.1.12 there.

Layered context (#22) on branch `context-layers`: done when `test/context.jl` and the full suite are green and the
branch is merged.

## Active work

| Item | Branch | Issue | Next step |
|:--|:--|:--|:--|
| Layered context | `context-layers` | #22 | review, merge, push |
| Reactant extension: PatternVectors reach XLA as fills, concatenations and broadcasts of the pattern values, never as `n` values (D-008) | `main` (bfb9ab9) | #24 | merged; strided sums for `dot` measured slower than the lazy reduction on the CPU, dropped |
| `dot` as a lazy reduction, Mooncake rule on `pattern_dot` (D-009) | `main`, 0.1.10 | #26 | released; measured downstream 2026-11-30: FinancialFFT Lewis (one site) 2-10% faster with `dot`, adopted (269053d); VibratoMonteCarlo has no site (dense weights) |

## Known issues

| Issue | Symptom | Workaround |
|:--|:--|:--|
| FluxML/Zygote.jl#1602 | Zygote mis-differentiates dense references with `ifelse` | `@test_broken` cases |
| local Enzyme on Julia 1.13 | `test_Enzyme.jl` aborted at line 37 locally (`handleKnownCallDerivatives`), not on CI | CI on Julia 1 |
| Enzyme on CUDA | fails on the MX150 even for dense `CuArray`s; `MixedDuplicated` with a `PatternVector` | not verifiable on this machine |

## Technical debt

- `Project.toml` allows `Mooncake = "0.5"`, but `Mooncake.Nfwd` (used by the extension) exists only since 0.5.25: raise
  the floor.
- `pattern_to_vector_pullback` allocates a dense vector per pattern field for a dense cotangent; a lazy sum with the
  wrapped broadcast style removes them (tried 2026-10-28, not committed).
- Mooncake rule: a cap on K (differentiable arguments) in `_is_primitive`, above which the derived rule is faster
  (crossover not measured); deduplicating repeated arguments not implemented (`mooncake.md`).
- Possible EnzymeRule for `materialize_mixture` reusing the NDual approach (`autodiff.md`).
- Untracked local files: `src/04_patterns/symmetricpaddedfillpattern.jl`, `test/bench_zygote_mooncake.jl`, `etc/logo2.svg`.

## Working notes

Notes of an active initiative live next to this file as `state/YYYY-MM-DD-<topic>.md`. When the initiative ends, move
what stays true into `references/` or `references/decisions.md` and delete the note.
