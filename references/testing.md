# Testing

_What each test file checks, reference values, local versus CI._ (Layer 3 reference.)

| Test file | What | Reference values from |
|:--|:--|:--|
| `test/runtests.jl` | every pattern (indexing, ranges, broadcasts, `sum`), "Nested mixed broadcasts" (memory included), `dot`, sparse | the dense `collect` of the same vector |
| `test/test_Zygote.jl` | gradients per pattern, ChainRules pullbacks called directly, keyword `sum`, deferred cotangents, `dot` | Zygote on the dense vector |
| `test/test_Mooncake.jl` | structural tangent, the mixed rule (non-default style, Int8 weights, `ZeroPattern`), allocations per array | Zygote |
| `test/test_ReverseDiff.jl` | style precedence, gradients, `dot` | Zygote / dense |
| `test/test_Enzyme.jl` | scalar gradients, pattern gradients, size independence (n = 10^12) | Zygote, Mooncake |
| `test/cuda_tests.jl` | Zygote and Mooncake on `CuArray`s (opt-in, needs a GPU) | the CPU result |
| `test/context.jl` | the context layers follow the code | — |

- The tests call the public API only (D-013): the exported names, the pattern interface of the README, and the public
  functions of Base and of the AD packages on them. No `PatternVectors.internal(...)`, no `Base.get_extension`. An internal
  property is checked by what it changes outside: the calls of a counting function (`counted_product`, `CountedNumerator`),
  a value (`Inf` where a sparse vector stores nothing), the type of a result, the allocations.
- So an uncovered line is dead code, or in this list (Julia 1.10 and 1.13, 2026-12-22):

  | Uncovered | Why it stays |
  |:--|:--|
  | `ext/MooncakeExt.jl`: `frule!!` of `materialize_mixture`, `Directional`, `elementwise_tangent` of constants, scalars and dense arrays | the forward rule is for device arrays: `cuda_tests.jl`, local |
  | `ext/MooncakeExt.jl`: the `mixture_arg` overlay, `arg_role`, one or two lines that unpack the arguments of the rules of `pattern_dot` | AD compile time: evaluated or folded while the rule is compiled |
  | `ext/ReactantExt.jl` | not loaded on CI: `reactant/runtests.jl`, local |
  | `src/02_broadcast/flatten.jl` | the 1.10 branch: fully covered on 1.10, not compiled from 1.11 on |
  | `exclude_unknown_style_if_possible` with an `Unknown` style, on 1.10 only | evaluated by inference; `pv .* x .* y` in "Broadcast with an ArrayStyle{A} array" reaches it |

- `cuda_tests.jl` runs in an environment with PatternVectors (dev), CUDA, Zygote, ChainRulesCore, BenchmarkTools,
  Mooncake, Statistics.
- Mooncake's `TestUtils.test_rule` (reverse mode, `unsafe_perturb = true`) passes on the rule for the tested cases
  (checked by hand, not in the suite).
- Locally on Julia 1.13, `test_Enzyme.jl` aborted at line 37 even on Enzyme 0.13.218 (`handleKnownCallDerivatives`), not
  on CI (the LTS and the latest release).
- Allocations: `@allocated` on a function called once before, inside a function.
