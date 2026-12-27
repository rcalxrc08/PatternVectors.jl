```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Build, index, broadcast</p>
```

# Getting started

A `PatternVector` is a vector: it can be indexed, summed and broadcast as any other. It stores its length and the few values of its pattern.

```@raw html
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

## Simpson's rule

The weights of the quadrature rules on a uniform grid are patterns, `[1/2, 1, …, 1, 1/2]` for the trapezoid rule and `[1/3, 4/3, 2/3, …, 4/3, 1/3]` for Simpson's ([derivation](theory.md#Quadrature-weights)). With a `PatternVector` the integral is one
line, without index loops, on the CPU and on the GPU alike:

```@example usage
trapezoid_weights(n) = PatternVector(n, PaddedFillPattern(1/2, 1.0, 1/2))
simpson_weights(n) = PatternVector(n, PaddedEvenOddPattern(1/3, 4/3, 2/3, 1/3))
integrate(weights, f, h) = h * sum(weights(length(0:h:1)) .* f.(0:h:1)) # on [0, 1]
quadrature_error(weights, h) = abs(integrate(weights, exp, h) - (exp(1) - 1))
[quadrature_error(w, h) for h in (1/10, 1/20, 1/40), w in (trapezoid_weights, simpson_weights)]
```

Halving the step divides the error by 4 with the trapezoid rule and by 16 with Simpson's:

```@example usage
[quadrature_error(w, 1/20) / quadrature_error(w, 1/40) for w in (trapezoid_weights, simpson_weights)]
```

`dot(w, y)` from LinearAlgebra gives the same result with broadcasts and a reduction only, so that it runs on the
device of `y`. FinancialFFT.jl and VibratoMonteCarlo.jl take their quadrature weights from these patterns.

## New patterns

A pattern is an immutable struct subtyping `AbstractPattern{T}`, and it can be defined outside the package. The
methods below are all that is needed; as an example, a pattern repeating three values, `[a, b, c, a, b, c, …]`:

```@example cyclic
using PatternVectors, ChainRulesCore
import PatternVectors: AbstractPattern, ArrayStylePatternVector, pattern_minimum_size, getindex_pattern,
    getindex_pattern_range, materialize_pattern, flat_index, determine_mixed_pattern, pattern_to_vector_pullback

struct CyclicPattern{T} <: AbstractPattern{T}
    a::T
    b::T
    c::T
end

# 1. Smallest length the pattern is defined for
pattern_minimum_size(::CyclicPattern) = 3

# 2. Element at index `ind` of a vector of length `n`
getindex_pattern(x::CyclicPattern, ind::Int, ::Int) = (x.a, x.b, x.c)[mod1(ind, 3)]

# 3. Indexing with a range: returns the new length and pattern
getindex_pattern_range(x::CyclicPattern, r::AbstractRange{Int}, n::Int) =
    length(r), CyclicPattern(ntuple(k -> getindex_pattern(x, r[k], n), 3)...)

# 4. Broadcast: evaluate the function once per distinct value (`flat_index(arg, k)` is element k of any argument)
function materialize_pattern(bc::Base.Broadcast.Broadcasted{ArrayStylePatternVector{P}}) where {P <: CyclicPattern}
    bc_f = Broadcast.flatten(bc)
    n = length(first(Broadcast.combine_axes(bc_f.args...)))
    return n, CyclicPattern(ntuple(k -> bc_f.f(flat_index.(bc_f.args, k)...), 3)...)
end

# 5. Pattern resulting from broadcasting with other patterns (UnknownPattern, i.e. no result, otherwise)
determine_mixed_pattern(::Type{<:CyclicPattern{L}}, ::Type{<:CyclicPattern{M}}) where {L, M} = CyclicPattern{promote_type(L, M)}
determine_mixed_pattern(::Type{<:FillPattern{L}}, ::Type{<:CyclicPattern{M}}) where {L, M} = CyclicPattern{promote_type(L, M)}
determine_mixed_pattern(::Type{<:ZeroPattern{L}}, ::Type{<:CyclicPattern{M}}) where {L, M} = CyclicPattern{promote_type(L, M)}

# 6. Optional but recommended: O(1) sum (the default iterates over all elements)
function Base.sum(x::PatternVector{T, <:CyclicPattern}) where {T}
    q, r = divrem(x.n, 3)
    return (q + (r >= 1)) * x.pattern.a + (q + (r >= 2)) * x.pattern.b + q * x.pattern.c
end
nothing # hide
```

`determine_mixed_pattern` is checked in both argument orders, so each pair is defined once. The new pattern works as
the others:

```@example cyclic
c = PatternVector(8, CyclicPattern(1.0, 2.0, 3.0))
exp.(c) .+ PatternVector(8, FillPattern(1.0))
```

### Differentiating a new pattern

Enzyme and Mooncake need nothing more. Mooncake's rule for broadcasts mixing `PatternVector`s and arrays
differentiates `getindex_pattern` on the pattern rebuilt from dual numbers with its positional constructor
(`CyclicPattern(a, b, c)`), so all fields must have the element type. Zygote needs `pattern_to_vector_pullback`, which
maps a cotangent vector `Δ` (dense or `PatternVector`) onto the pattern fields, together with the rule for the
constructor:

```julia
function ChainRulesCore.rrule(::Type{CyclicPattern}, a, b, c)
    CyclicPattern_pb(Δ) = NoTangent(), Δ.a, Δ.b, Δ.c
    return CyclicPattern(a, b, c), CyclicPattern_pb
end

function pattern_to_vector_pullback(::Type{<:CyclicPattern{T}}, Δ, n) where {T}
    o, z = one(T), zero(T)
    return CyclicPattern(sum(Δ .* PatternVector(n, CyclicPattern(o, z, z))),
                         sum(Δ .* PatternVector(n, CyclicPattern(z, o, z))),
                         sum(Δ .* PatternVector(n, CyclicPattern(z, z, o))))
end
```

The patterns in [`src/04_patterns`](https://github.com/rcalxrc08/PatternVectors.jl/tree/main/src/04_patterns) follow the
same structure.

## Testing

```julia
using Pkg
Pkg.test("PatternVectors")
```

The tests cover the patterns and the broadcasts, then Zygote, ReverseDiff, Mooncake and Enzyme.
