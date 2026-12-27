```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> A few values and a linear map</p>
```

# Patterns as linear maps

A vector of ``n`` elements with ``k`` distinct values is a small vector multiplied by a matrix that is never formed. This is why a broadcast costs ``k`` evaluations instead of ``n``, and why a gradient with respect to the vector has ``k``
numbers in it.

```@raw html
</div>
```

## The matrix of a pattern

A pattern splits the indices ``\{1, \dots, n\}`` in ``k`` classes and gives a value ``\theta_j`` to each. Let ``c(i)`` be the class of ``i``, and ``P`` the ``n \times k`` matrix with ``P_{ij} = 1`` when ``c(i) = j`` and 0 otherwise. The vector is

```math
v = P\, \theta , \qquad v_i = \theta_{c(i)} .
```

Every row of ``P`` has a single 1, and ``P^\top P = \mathrm{diag}(m_1, \dots, m_k)``, with ``m_j`` the number of indices of the class ``j``. The seven patterns differ in ``c`` only:

| Pattern | Values | Classes |
|:--|:--|:--|
| [`ZeroPattern`](@ref) | none | all the elements are zero |
| [`FillPattern`](@ref) | 1 | all the indices |
| [`InitialValuePattern`](@ref) | 2 | the first index, the others |
| [`FinalValuePattern`](@ref) | 2 | the others, the last index |
| [`PaddedFillPattern`](@ref) | 3 | the first index, the inside, the last index |
| [`EvenOddPattern`](@ref) | 2 | the two parities |
| [`PaddedEvenOddPattern`](@ref) | 4 | the first index, the two parities inside, the last index |

The matrix can be read from the package, a column for each value:

```@example theory
using PatternVectors, LinearAlgebra
n = 7
θ = [0.2, 2.3, -0.5, 1.3]
vector(θ) = PatternVector(n, PaddedEvenOddPattern(θ...))
P = reduce(hcat, [collect(vector(Float64.(1:4 .== j))) for j in 1:4])
```

```@example theory
P * θ == vector(θ), diag(P' * P)
```

## Broadcasts

!!! theorem "A broadcast acts on the values"
    For every function ``f``, ``f.(P\, \theta) = P\, f.(\theta)``.

    Let ``v = P\, \theta`` and ``w = Q\, \eta`` be two patterns of the same length, and ``R`` a pattern whose classes are finer than those of both: every class of ``R`` is inside one class of ``P`` and inside one class of ``Q``. Then
    ``P = R M`` and ``Q = R N``, with ``M`` and ``N`` matrices of zeros and ones, and

    ```math
    f.(v, w) = R\, f.(M \theta, N \eta) .
    ```

!!! details "Proof"
    The element ``i`` of ``f.(P\, \theta)`` is ``f(\theta_{c(i)})``, which is the element ``i`` of ``P\, f.(\theta)``.

    For the second statement let ``M_{jl} = 1`` when the class ``j`` of ``R`` is inside the class ``l`` of ``P``. Then ``(R M)_{il} = 1`` exactly when ``i`` is in the class ``l``, that is ``P = R M``, and ``v = R\, (M \theta)``. In the same way
    ``w = R\, (N \eta)``. Both vectors are now values on the classes of ``R``, and ``f`` acts element by element on them.

So `exp.(w)` with the weights of Simpson calls `exp` four times, whatever the length, and the result is a pattern again. For two patterns the package takes the coarsest ``R`` among its own: an `EvenOddPattern` with a `FillPattern` gives an
`EvenOddPattern`, an `InitialValuePattern` with a `FinalValuePattern` gives a `PaddedFillPattern`, and a `PaddedFillPattern` with an `EvenOddPattern` gives a `PaddedEvenOddPattern`, which is finer than all the others.

With a dense vector ``x`` there is nothing to save in ``f.(v, x)``: it has ``n`` different elements. There the gain is in the memory, since ``v_i = \theta_{c(i)}`` is computed from the index inside the fused loop, and the vector is never written.

## Reductions

!!! theorem "Sums and dot products"
    ``\sum_i v_i = \sum_{j=1}^{k} m_j\, \theta_j``, and for two patterns ``v = P\, \theta`` and ``w = P\, \eta`` on the same classes ``v \cdot w = \sum_{j=1}^{k} m_j\, \theta_j\, \eta_j``.

!!! details "Proof"
    ``\mathbf{1}^\top P\, \theta`` is the first formula, because the sum of the column ``j`` of ``P`` is ``m_j``. The second one is ``\theta^\top P^\top P\, \eta``, with ``P^\top P`` diagonal.

The counts ``m_j`` are known from the length, so both cost ``O(k)``.

## Gradients

Reverse mode carries the derivative of a scalar ``y`` with respect to every intermediate result, its cotangent ``\bar v = \partial y / \partial v``.

!!! theorem "The gradient on the values"
    If ``v = P\, \theta`` then ``\bar\theta = P^\top \bar v``, that is

    ```math
    \bar\theta_j = \sum_{i\,:\,c(i) = j} \bar v_i .
    ```

    When ``\bar v`` is itself a pattern on the same classes, ``\bar v = P\, \eta``, then ``\bar\theta_j = m_j\, \eta_j``.

!!! details "Proof"
    ``y`` depends on ``\theta`` through ``v`` only, so ``\partial y / \partial \theta_j = \sum_i \bar v_i\, \partial v_i / \partial \theta_j = \sum_i \bar v_i\, P_{ij}``. The second statement is ``P^\top P\, \eta``.

The two cases are the two rows of the tables in [Performance](performance.md). In `sum(w .* x)` the cotangent of `w` is the dense `x`, and the gradient is one pass that adds each element to one of ``k`` accumulators, without a dense vector for ``\bar v``.
In `sum(exp.(w) .* w)` everything is a pattern, and the cost of the gradient does not depend on ``n``. The numbers are those of the dense computation, up to the rounding of the sums:

```@example theory
using Zygote
x = [0.3, -1.2, 0.7, 2.1, 0.4, -0.6, 1.5]
gradient = only(Zygote.gradient(θ -> sum(sin.(vector(θ)) .* x), θ))
gradient ≈ P' * (cos.(P * θ) .* x)
```

The cotangent of `sum(x)`, for any vector `x`, is the simplest pattern: a constant vector. The rule of the package returns it as a `FillPattern`, see [Automatic differentiation](ad.md).

## Quadrature weights

The weights of a quadrature rule on a uniform grid are a few distinct values, repeated: a pattern. The formulas of this section are not typed by hand: they are generated when this site is built with
[Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl), and the build checks that the weights they give are the patterns of the package.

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

so halving ``h`` divides the error by 4 with the trapezoid rule and by 16 with Simpson's, as measured in [Getting started](usage.md).
