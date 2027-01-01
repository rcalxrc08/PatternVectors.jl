# Use a pattern

A [`PatternVector`](@ref) is a length and a pattern. The pattern has the values and says where they go. After that it is a vector like any other.

## Choose the pattern

- **The same value everywhere**: [`FillPattern`](@ref)`(a)`, or [`ZeroPattern`](@ref)`(0.0)` for zeros
- **The first value is different**: [`InitialValuePattern`](@ref)`(first, others)`
- **The last value is different**: [`FinalValuePattern`](@ref)`(others, last)`
- **Both ends are different**: [`PaddedFillPattern`](@ref)`(first, inside, last)`, as the weights of the trapezoid rule
- **Two values that alternate**: [`EvenOddPattern`](@ref)`(a, b)`, `a` at the odd places
- **Two values that alternate between two ends**: [`PaddedEvenOddPattern`](@ref)`(first, a, b, last)`, as the weights of Simpson's rule
- **Another layout**: [write it](#New-patterns)

```@example usage
using PatternVectors
PatternVector(7, EvenOddPattern(1.0, -1.0))
```

```@example usage
PatternVector(7, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0))
```

The values of a pattern must have one type: write `1.0` and not `1` next to a `4.0`. The values can also be `Float32`, integers or dual numbers.

## Broadcast

Between patterns, a function runs once for each value, and the result is a pattern:

```@example usage
x = PatternVector(10, EvenOddPattern(0.2, 2.3))
z = PatternVector(10, PaddedEvenOddPattern(0.2, -2.0, 4.0, 2.3))
@. sin(x) + exp(z)
```

With any other array the result is an array of that type, computed in one loop. The parts with patterns only are still computed once for each value: here `sin` runs twice, not ten times.

```@example usage
y = collect(1.0:10.0)
@. sin(x) * y + z
```

Write the whole formula in one broadcast, as here. If you store `w .* y` first, you create a full vector.

## Index and sum

A range gives a pattern again, and a sum does not go through the elements:

```@example usage
z[2:2:8], sum(z)
```

## Integrate with Simpson's rule

The weights of the rules on a uniform grid are patterns ([derivation](theory.md#Quadrature-weights)):

```@example usage
trapezoid(n) = PatternVector(n, PaddedFillPattern(1 / 2, 1.0, 1 / 2))
simpson(n) = PatternVector(n, PaddedEvenOddPattern(1 / 3, 4 / 3, 2 / 3, 1 / 3))
function integrate(rule, f, a, b, n)   # an odd n for Simpson
    x = range(a, b, length = n)
    return step(x) * sum(rule(n) .* f.(x))
end
exact = exp(1) - 1
[integrate(rule, exp, 0, 1, n) - exact for n in (11, 21, 41), rule in (trapezoid, simpson)]
```

Each row has half the step of the one above. The error falls by 4 with the trapezoid rule, and by 16 with Simpson's.

For a result on a GPU without a temporary array use `dot(simpson(n), y)` of LinearAlgebra.

## Use a GPU

Nothing changes, because a pattern has no memory of its own to move. Write its values in the type of the other array:

```julia
using CUDA
y = cu(randn(Float32, 10))
signs = PatternVector(10, EvenOddPattern(1.0f0, -1.0f0))
@. signs * y   # a CuArray
```

## New patterns

A layout that is not in the list is a type of your own, in your code, and a few methods. This one repeats three values, `[a, b, c, a, b, c, …]`:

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

Define each pair of `determine_mixed_pattern` once: the package tries both orders. The new pattern works as the others:

```@example cyclic
c = PatternVector(8, CyclicPattern(1.0, 2.0, 3.0))
exp.(c) .+ PatternVector(8, FillPattern(1.0))
```

### Differentiating a new pattern

Enzyme and Mooncake need nothing more, if all the fields have the element type. Zygote needs two methods: `pattern_to_vector_pullback`, which adds up a derivative for each element into one for each value, and the rule of the constructor:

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

The patterns in [`src/04_patterns`](https://github.com/rcalxrc08/PatternVectors.jl/tree/main/src/04_patterns) follow the same structure.

## Similar packages

- [FillArrays.jl](https://github.com/JuliaArrays/FillArrays.jl): arrays of any dimension with one value. A broadcast of a function with three arguments, such as `muladd`, turns them into full arrays
- [LazyArrays.jl](https://github.com/JuliaArrays/LazyArrays.jl): arrays joined and computed later. They can have different ends, and a broadcast runs the function for each element
- [SparseArrays](https://github.com/JuliaSparse/SparseArrays.jl): vectors that are zero almost everywhere
- [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl): short vectors whose elements are all different
