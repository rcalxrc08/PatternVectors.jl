```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 01</span> Build, index, broadcast</p>
```

# Getting started


```@raw html
<div class="fc-meta"><span>patterns</span><span>broadcasting</span><span>quadrature weights</span><span class="is-live">computed at build time</span></div>
<nav class="fc-toc">
<a href="#Building-a-PatternVector"><b>01</b>Building a PatternVector</a>
<a href="#Indexing"><b>02</b>Indexing</a>
<a href="#Broadcasting"><b>03</b>Broadcasting</a>
<a href="#Quadrature-weights"><b>04</b>Quadrature weights</a>
<a href="#Testing"><b>05</b>Testing</a>
</nav>
</div>
```
## Building a PatternVector

A [`PatternVector`](@ref) is built from a length and a pattern. All the values of a pattern must have the same type,
and the length must be at least the minimum length of the pattern.

```@example usage
using PatternVectors
x = PatternVector(7, EvenOddPattern(0.2, 2.3))
```

```@example usage
initial_value, value_even, value_odd, final_value = 0.2, 2.3, -0.2, 1.3
PatternVector(7, PaddedEvenOddPattern(initial_value, value_even, value_odd, final_value))
```

## Indexing

A `PatternVector` is closed under indexing with ranges:

```@example usage
apv = PatternVector(70, PaddedEvenOddPattern(0.2, -2.0, 4.0, 2.3))
apv[1:7:50]
```

## Broadcasting

A scalar function broadcast over a `PatternVector` is evaluated once per distinct value and returns a
`PatternVector`:

```@example usage
av = PatternVector(10, EvenOddPattern(0.2, -2.0))
@. sin(av)
```

Broadcasting between `PatternVector`s returns a `PatternVector`; broadcasting a `PatternVector` with **any** other
`AbstractArray` returns an array of the other type, computed in one fused loop:

```@example usage
x = PatternVector(10, EvenOddPattern(0.2, 2.3))
y = randn(10)
z = PatternVector(10, PaddedEvenOddPattern(0.2, -2.0, 4.0, 2.3))
@. sin(x) * y + z
```

In a mixed broadcast, a sub-expression on `PatternVector`s only is still evaluated on the patterns: in
`exp.(x) .* y`, `exp` is called twice, not ten times.

## Quadrature weights

The weights of a quadrature rule on a uniform grid are a few distinct values, repeated: a pattern. This section
derives them. The formulas are not typed by hand: they are generated when this site is built with
[Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl), and the build checks that the weights it derives are
the patterns used below.

### Newton–Cotes rules

A closed Newton–Cotes rule integrates over a panel of ``n`` steps ``h`` the polynomial of degree ``n`` that interpolates
``f`` at its ``n + 1`` nodes, ``f_j = f(j h)``. Its weights solve the moment equations
``\sum_j w_j j^k = n^{k+1} / (k + 1)``, ``k = 0, \ldots, n``, here in exact rational arithmetic:

```@eval
Main.DocumentationFormulas.newton_cotes_weights()
```

### Error of one panel

Expanding ``f`` in a Taylor series around the middle ``m`` of the panel, with its derivatives as symbols, the
difference between the integral and the rule is a series in ``h``:

```@eval
Main.DocumentationFormulas.panel_errors()
```

The first term is the error of the rule. Simpson's rule interpolates with a parabola, yet it integrates every cubic
exactly: by symmetry around ``m`` the odd powers cancel, so its error starts at ``f^{(4)}``, two orders above the
trapezoid's. Only even derivatives appear in either series, which is why Richardson extrapolation of the trapezoid
rule (Romberg's method) gains two orders at each step.

### From panels to patterns

The composite rule puts the panels side by side over ``[a, b]``, and a node shared by two panels gets both weights.
The weights are then constant inside, alternating for Simpson, with their own values at the two ends:

```@eval
Main.DocumentationFormulas.composite_weights()
```

that is `PaddedFillPattern(1/2, 1, 1/2)` and `PaddedEvenOddPattern(1/3, 4/3, 2/3, 1/3)`, whatever the number of nodes
(odd, for Simpson). Summing the errors of the ``(b - a) / (n h)`` panels gives, for some ``\xi`` in ``[a, b]``:

```@eval
Main.DocumentationFormulas.composite_errors()
```

so halving ``h`` divides the error by 4 with the trapezoid rule and by 16 with Simpson's. The weights as a
`PatternVector`, without index loops, on CPU and GPU alike:

```@example usage
trapezoid(f_x, h) = h * sum(PatternVector(length(f_x), PaddedFillPattern(1/2, 1.0, 1/2)) .* f_x)
simpson(f_x, h) = h * sum(PatternVector(length(f_x), PaddedEvenOddPattern(1/3, 4/3, 2/3, 1/3)) .* f_x)
quadrature_error(rule, h) = abs(rule(exp.(0:h:1), h) - (exp(1) - 1))
[(h = h, trapezoid = quadrature_error(trapezoid, h), simpson = quadrature_error(simpson, h)) for h in (1/10, 1/20, 1/40)]
```

The ratios of consecutive errors are the orders above:

```@example usage
[quadrature_error(rule, 1/20) / quadrature_error(rule, 1/40) for rule in (trapezoid, simpson)]
```

`dot(w, f_x)` from LinearAlgebra gives the same result with broadcasts and a reduction only, so that it runs on the
device of `f_x`. FinancialFFT.jl and VibratoMonteCarlo.jl take their quadrature weights from these patterns.

## Testing

```julia
using Pkg
Pkg.test("PatternVectors")
```

The tests cover the patterns and the broadcasts, then Zygote, ReverseDiff, Mooncake and Enzyme.
