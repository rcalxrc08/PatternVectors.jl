```@raw html
<div class="fc-hero fc-hero-wide">
<div class="fc-hero-text">
```

# Long vectors with a few values

```@raw html
<p class="fc-lede">The weights of Simpson's rule are 1, 4, 2, 4, 2, …, 4, 1: four values, however long the vector is. PatternVectors.jl stores the four values and the rule, and the result is still a vector that you can index, sum and broadcast, on a CPU, on a GPU and inside a gradient.</p>
<nav class="fc-cta" aria-label="Start here">
<a class="fc-btn fc-btn-primary" href="usage/">Learn how to use it</a>
<a class="fc-btn" href="https://github.com/rcalxrc08/PatternVectors.jl">View the source on GitHub</a>
</nav>
</div>
<div class="fc-pair">
<div class="fc-pair-code">
```

```@example home
using PatternVectors

# 21 points between 0 and 1
n = 21
x = range(0, 1, length = n)

# the weights: the first, those at even places,
# those at odd places, the last
simpson = PaddedEvenOddPattern(1 / 3, 4 / 3, 2 / 3, 1 / 3)
w = PatternVector(n, simpson)

# the integral of the exponential
integral = step(x) * sum(w .* exp.(x))

(error = integral - (exp(1) - 1), bytes = sizeof(w))
```

```@raw html
</div>
<figure class="fc-pair-figure">
<img src="assets/figures/hero-dark.svg" width="960" height="720" alt="The 21 weights as bars of four colours, and below them the four numbers that the vector stores.">
<img src="assets/figures/hero-light.svg" width="960" height="720" alt="The 21 weights as bars of four colours, and below them the four numbers that the vector stores.">
<figcaption>Above, the 21 weights that you see when you index the vector. Below, what is in memory. With a million weights it is the same.</figcaption>
</figure>
</div>
</div>
```

The code on this page runs each time the site is built, and the picture shows its result.

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once. Type `]` in the Julia prompt, then:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add PatternVectors
```

## What it does

### A function runs once for each value

With vectors of this package only, a broadcast computes the few values and keeps the rule. Here `exp` runs four times for a trillion elements:

```@example home
long = PatternVector(10^12, simpson)
sum(exp.(long))
```

### It fuses with your arrays

Together with a `Vector` or a `CuArray`, the broadcast is one loop over that array, and the result has its type. The pattern is never written out:

```@example home
y = randn(5)
signs = PatternVector(5, EvenOddPattern(1.0, -1.0))
@. signs * y + 1
```

### A gradient stays small

The derivative in the vector is the derivative in its few values, so it has the same size. Here the gradient is computed at a length where a normal vector does not fit in memory:

```@example home
using Zygote
Zygote.gradient(v -> sum(v .* v), long)[1]
```

[Differentiate through a pattern](ad.md) has the code for Zygote, Mooncake and Enzyme.

## Is it for you?

It is, if your code has long vectors with a known layout: quadrature weights, signs that alternate, a value that is different at the ends of a grid. You gain most on a GPU and inside gradients. On a CPU, a loop with an `ifelse` is as fast for a sum, and this package gives you the same speed without the loop.

It is not for vectors with many different values, and not for matrices. For those, or for a vector with one value, see the [similar packages](usage.md#Similar-packages).

[FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/) and [VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) use it for the weights of their integrals.

## Where to go next

- To build your vector: [Use a pattern](usage.md)
- With a layout that is not here: [Add a pattern](usage.md#New-patterns)
- To know what you gain: [What you gain](performance.md)
- To know why it works: [Patterns as linear maps](theory.md)
