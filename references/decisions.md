# Decisions

_Architecture decisions, oldest first. Append; a reversed decision gets a new entry that says "supersedes D-NNN"._
(Layer 3 reference.) Read before a refactor: a structure that looks accidental may be an entry here. Details stay in
the reference each entry points to.

## D-001 (2026-10-26, f3d96b7; simplified 2026-11-02, d217bc8) One Mooncake rule, on `materialize_mixture`

- **Decision:** Mooncake gets no rule for `PatternVector` (structural tangent) and one reverse rule for mixed
  broadcasts, hooked on `materialize_mixture`, recomputing `f` once per differentiable argument with an NDual seed.
- **Why:** three versions measured (`mooncake.md`): the recompute version is the fastest for cheap `f` on the CPU and
  in every measured case on the GPU, with 111 → 84 lines.
- **Consequences:** `materialize_mixture` stays the single hook; ChainRulesCore rules are never `@from_rrule`d.
- **Status:** active

## D-002 (2026-11-01, 2f923fc; 0.1.5) Fuse nested mixed broadcasts, fold scalar arithmetic

- **Decision:** mixed sub-expressions stay lazy and fuse; pattern-only ones are evaluated on the patterns; only plain
  scalar arithmetic is folded once.
- **Why:** eager mixed sub-expressions took 4x the memory (`a * real(s * y)`), nested scalars 67x (`a / (2 * pi)`).
- **Consequences:** the promises of `broadcast.md`, pinned by "Nested mixed broadcasts"; rule in `CLAUDE.md`.
  `//` joined the folded operations in #31 (a Rational literal was built per element).
- **Status:** active

## D-003 (2026-11-03, d20937f; 0.1.6) `dot` with broadcasts and a reduction only

- **Decision:** `dot` of PatternVectors is written with broadcasts and a reduction, never element indexing.
- **Why:** the generic `dot` indexes element by element and broke Zygote on `CuArray`s (#4).
- **Consequences:** `src/05_linearalgebra/`; ReverseDiff pairs in its extension (45a9299).
- **Status:** active

## D-004 (2026-11-14, 0d767ea; 0.1.8) Pullbacks unthunk; the `sum` rule covers every vector

- **Decision:** every pullback unthunks its cotangent; `rrule(sum, ::AbstractVector)` stays on every vector.
- **Why:** Zygote ≥ 0.7.17 thunks broke GPU gradients (#19); the O(1) `FillPattern` cotangent is up to 8x faster on the
  CPU and 2x on the GPU than Zygote's own rule (#20).
- **Consequences:** rule in `CLAUDE.md`; `autodiff.md`.
- **Status:** active

## D-005 (2026-11-14, 709f3fc; 0.1.9) Error paths out of line

- **Decision:** throws inside functions that run in differentiated code are `@noinline` functions.
- **Why:** the inlined length check allocated in every broadcast `materialize`; Enzyme ≥ 0.13.219 aborted on it
  (EnzymeAD/Enzyme.jl#4053, #15). Fixed upstream in 0.13.221; kept as good practice.
- **Consequences:** rule in `CLAUDE.md`.
- **Status:** active

## D-006 (2026-11-14, 28fe6d7; 0.1.9) Own `rrule` for `dot`

- **Decision:** `dot_rrule` for `dot` with a `PatternVector`: no `w .* y` forward, a `PatternVector` cotangent.
- **Why:** 1.3-1.75x less memory and 1.2-1.5x faster on the GPU at n = 10^6 (#21); ChainRules' generic rule gained
  nothing over `sum(w .* y)`.
- **Consequences:** FinancialFFT and VibratoMonteCarlo measured neutral and keep `sum` (`autodiff.md`).
- **Status:** active

## D-007 (2026-11-22) Layered context (ICM)

- **Decision:** the repository context follows the Interpretable Context Methodology: `CLAUDE.md` (L0), `CONTEXT.md`
  routing (L1), stage contracts (L2), `references/` (L3), `state/` (L4); `test/context.jl` keeps it in sync (#22).
- **Why:** the same layout worked in FinancialCalibrator and VibratoMonteCarlo; a single `CLAUDE.md` loads everything
  for every task and drifts.
- **Consequences:** every source file belongs to a stage folder and its contract; `MOONCAKE_NOTES.md` became
  `references/mooncake.md`.
- **Status:** active

## D-008 (2026-11-27) PatternVectors reach XLA as structure, never as n values

- **Decision:** `ReactantExt` hands Reactant a PatternVector built from fills, concatenations and broadcasts of its
  pattern values (`traced_array`), numbers behind an `optimization_barrier`; `getindex_pattern` takes any index type
  (a traced one included).
- **Why:** Reactant's default turns any unknown array into a dense constant of its `n` values, which defeats the
  package; Reactant (below 1024 elements) and XLA (concatenations, comparisons with an iota) fold constant
  expressions back into one unless the scalars are opaque (`reactant.md`). Compile time stays constant in `n`
  (0.6 s against 15-35 s for a dense constant at 4·10^6), run time equal on CUDA.
- **Consequences:** a new pattern needs a `traced_array` method; `test/reactant/runtests.jl` fails when a constant of
  `n` elements appears. On XLA CPU on Windows the structured weights of a reduction run 2-5x slower than a dense
  constant (its custom YNNPACK fusion takes no concatenation, EnzymeAD/Reactant.jl#3854; Linux is not affected),
  accepted for the compile time and the program size.
- **Status:** active

## D-009 (2026-11-28) `dot` with a dense array is a lazy reduction, with its own Mooncake rule

- **Decision:** `pattern_dot` reduces the lazy broadcast `dot.(x, y)` in the unwrapped style of the dense array
  (`reduce_dot`) instead of materializing it; Mooncake gets a rule on `pattern_dot` for a PatternVector and a dense
  array (real floats, or constant integer weights), a second hook next to `materialize_mixture` (amends D-001).
- **Why:** the materialized products cost an array of `n` and a second pass: the lazy reduction is 4-7x faster on the
  CPU and 2-3x on CUDA at 10^6, and every AD backend gains or stays equal (`autodiff.md`). Without its own rule
  Mooncake differentiates the reduction element by element (20-50% slower on the CPU) and cannot differentiate
  GPUArrays' `mapreduce` on CUDA; with it Mooncake gets 7-24% faster than before.
- **Consequences:** the reduction must keep the unwrapped style (Base's reduction of a `PatternMixtureArrayStyle`
  broadcast indexes element by element); any other Mooncake path for `dot` (complex, views, mixed precision) stays the
  derived rule. FinancialFFT and VibratoMonteCarlo can measure `dot` again against `sum(w .* y)`.
- **Status:** active

## D-010 (2026-12-09, #28) Forwarding methods carry type parameters for their functions and varargs

- **Decision:** `materialize_mixture(style, f::F, args::Vararg{Any, N}) where {F, N}`; every method that only passes a
  `Function`, a `Type` or a `Vararg` on to another call declares it with a type parameter (`conventions.md`).
- **Why:** Julia does not specialize on such arguments when the body does not call them, so every mixed broadcast was a
  dynamic dispatch building its `Broadcasted` at run time. With the parameters, `w .* x` (n = 4001, PaddedEvenOddPattern)
  drops from 8 to 3 allocations and from 4.5 to 3.1 μs; `sum(w .* exp.(x))` from 8 to 3 allocations, its time (31-35 μs)
  within the noise (2026-12-09, fresh processes, Julia 1.13, i7-8550U).
- **Consequences:** the Mooncake rule still matches the call through `Vararg` (unchanged). The same pattern in
  FinancialMonteCarlo is tracked in FinancialMonteCarlo#104.
- **Status:** active

## Search visibility (2026-12-02)

The docs set `canonical` to https://rcalxrc08.github.io/PatternVectors.jl/, so the versioned and unversioned copies of a page count as one for search
engines, and `CITATION.cff` gives GitHub and Zenodo the citation metadata; the GitHub description, homepage and topics
were set at the same time.

## D-011 (2026-12-17, #33) Mooncake forward mode of the mixed broadcasts: one rule, all arguments seeded at once

- **Decision:** `materialize_mixture` is a Mooncake primitive in forward mode too (`frule!!` in `ext/MooncakeExt.jl`):
  `f` evaluated once with every differentiable argument seeded as an `NDual{T,1}` whose partial is its tangent, a
  PatternVector's tangent entering as the PatternVector of its field tangents. Same signatures as the reverse rule
  (`mixture_supported`), plus `f` inferring to `NDual{T,1}` with all differentiable arguments seeded together.
- **Why:** Mooncake's own forward mode on a CUDA broadcast threads its partials through GPU arrays and float scalars
  only, so a PatternVector argument failed there (`ArgumentError: broadcasting over CuArray does not support a
  differentiable argument`); with the rule the #33 matrix passes on CPU and CUDA.
- **Consequences:** only with a device array among the arguments: on host `Array`s Mooncake's own forward mode works
  and was 1.2-2.7x faster (the rule materializes the NDuals and splits them). `mooncake.md` describes the rule. `pattern_dot` gets a forward rule too (bilinear: two
  `pattern_dot`s): Mooncake's own forward derivative works on the CPU but refused the PatternVector on the device.
- **Status:** active

## D-012 (2026-12-22, #39, FinancialFFT.jl#137) On Julia 1.10, the `Broadcast.flatten` of Julia 1.11

- **Decision:** `flatten_broadcast` is Base's `Broadcast.flatten` from Julia 1.11 on, and the same construction written here
  (`src/02_broadcast/flatten.jl`) on 1.10.
- **Why:** 1.10 does not infer the flat function of a nested broadcast such as `w ./ (1 .+ x .^ 2)`: the result was an
  `AbstractVector`, every element a dynamic call, `mixture_supported` false for the Mooncake rule (152 MB for a gradient on
  10^4 elements) and Enzyme stopped at the call. JuliaLang/julia#43322 rewrote it for 1.11. Measured on 1.10.13 with
  FinancialFFT.jl, Heston, 13 strikes: `LewisMethod(600, 20000)` 57 -> 3.3 ms (590048 -> 26 allocations), `LewisMethod(1e-8)`
  3.1 -> 0.24 ms, `CarrMadanLewisMethod(600, 14)` 58 -> 4.8 ms.
- **Consequences:** nothing changes from 1.11 on. The file goes with the support of Julia 1.10.
- **Status:** superseded by D-015

## D-013 (2026-12-22, #40) Tests through the public API only

- **Decision:** the tests call the exported names, the documented pattern interface, and the public functions of Base and
  of the AD packages on them; no internal function and no `Base.get_extension`.
- **Why:** a test of an internal colours its lines, so code that no public call reaches looks covered. It can also hide a
  failure: `combine_styles` with a tracked scalar gave the right style, while the broadcast itself failed (a PatternVector
  was not `IndexLinear`, which ReverseDiff requires).
- **Consequences:** `testing.md` lists the uncovered lines and why each stays; any other one is dead code, to delete. The
  audit found none.
- **Status:** active

## D-014 (2026-12-24) The benchmarks run with AirspeedVelocity.jl

- **Decision:** `benchmark/benchmarks.jl` defines `SUITE`, and AirspeedVelocity.jl's GitHub action compares it with the default branch on every
  pull request, in one comment. The same layout and the same workflow file in every package of the author. The scripts whose numbers are in the
  docs or in the references stay in `benchmark/`, run by hand.
- **Why:** the packages had five runners of their own; the one here listed the timings of a commit and compared nothing. An established library replaces them (the author's choice, 2026-12-24).
- **Consequences:** `etc/benchmarks.jl` is now `benchmark/docs_tables.jl`; each version is measured once, in one process, on a shared runner, so a ratio beyond 20% is measured again in
  alternating processes before it is believed (rcalxrc08/FinancialFFT.jl#162). No timings on the pushes to the default branch.
- **Alternatives:** a package of the author with alternating processes (one more repository); identical scripts copied in every package.
- **Status:** active

## D-015 (2026-12-28) Julia 1.10 is not supported

- **Decision:** the compat floor is Julia 1.11, and CI runs the latest release only. A mixed broadcast is flattened by `Base.Broadcast.flatten`.
- **Why:** the author's choice (2026-12-27) for the packages that are not in the General registry. Of 1.10 only the workaround of D-012 was left here.
- **Consequences:** `src/02_broadcast/flatten.jl` is gone; nothing changes from 1.11 on, where `flatten_broadcast` was already Base's function.
- **Status:** active

## D-016 (2027-01-02) The suite has a row for each path, not a grid of cases

- **Decision:** 50 benchmarks in place of 266. Every pattern once alone, in a broadcast and in `dot`; then the use of the packages that depend on this one, `Int8` weights next to real, `Float32`, complex and dual arrays; gradients
  with the back-ends that have a rule here. Two dense rows as a control.
- **Why:** half of the rows timed dense vectors, which are Julia's; on pull requests that changed no code, 6 rows each time moved by more than 20%; 30 minutes. No row had `Int8` weights, `Float32`, complex numbers, `dot` or ReverseDiff.
- **Consequences:** how a row is chosen is in `benchmark/CONTEXT.md`.
- **Alternatives:** the same grid with fewer element types: it still would not measure what FinancialFFT calls.
- **Status:** active
