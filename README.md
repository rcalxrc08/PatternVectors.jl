# PatternVectors.jl <img src="etc/logo.png" width="40">
[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://rcalxrc08.github.io/PatternVectors.jl/)
[![CI](https://github.com/rcalxrc08/PatternVectors.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/PatternVectors.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/rcalxrc08/PatternVectors.jl/graph/badge.svg?token=GqpkxPrlXg)](https://codecov.io/gh/rcalxrc08/PatternVectors.jl)

PatternVectors.jl stores a long vector that has only a few values as those values and the rule that places them. The weights of Simpson's rule, `[1, 4, 2, 4, 2, …, 4, 1] / 3`, are four numbers, however long the vector is. The result is still a vector: you can index it, sum it and broadcast it, on a CPU, on a GPU and inside a gradient.

```julia
using PatternVectors

n = 21
x = range(0, 1, length = n)
w = PatternVector(n, PaddedEvenOddPattern(1 / 3, 4 / 3, 2 / 3, 1 / 3))   # the weights of Simpson's rule

step(x) * sum(w .* exp.(x))   # the integral of exp from 0 to 1
```

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add PatternVectors
```

## What it does

- **Between patterns, a function runs once for each value**, and the result is a pattern: `exp.(w)` calls `exp` four times
- **With a normal array, a broadcast is one loop** over that array, on its device, and the pattern is never written out
- **Gradients stay small**: Zygote, Mooncake and Enzyme differentiate the few values. [Differentiate through a pattern](https://rcalxrc08.github.io/PatternVectors.jl/ad/)
- **Patterns**: one value, a different first or last value, two values that alternate, with or without different ends. [Use a pattern](https://rcalxrc08.github.io/PatternVectors.jl/usage/) has the list, and how to add your own

It pays most on a GPU and inside gradients. On a CPU, a loop with an `ifelse` is as fast for a sum. [What you gain](https://rcalxrc08.github.io/PatternVectors.jl/performance/) has the times.

For arrays with one value see [FillArrays.jl](https://github.com/JuliaArrays/FillArrays.jl), and for vectors with many different values [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl) or a normal array.
