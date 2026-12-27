#Broacasting over PatternVector
abstract type AbstractArrayStylePatternVector <: Broadcast.AbstractArrayStyle{1} end
# Pattern is stored inside the style, to allow easier mixture patterns dispatching
struct ArrayStylePatternVector{P <: AbstractPattern} <: AbstractArrayStylePatternVector end
# Main link between PatternVector and its Broadcast style, unfortunately we are carrying the element type too.
Base.BroadcastStyle(::Type{<:PatternVector{T, P}}) where {T, P <: AbstractPattern} = ArrayStylePatternVector{P}()
# Mixture pattern determination for pattern with Unknown
determine_mixed_pattern(::Type{T}, ::Type{UnknownPattern}) where {T <: AbstractPattern} = T
determine_mixed_pattern(::Type{UnknownPattern}, ::Type{T}) where {T <: AbstractPattern} = T
# Default mixture pattern determination returns Unknown
determine_mixed_pattern(::Type{T}, ::Type{V}) where {T <: AbstractPattern, V <: AbstractPattern} = UnknownPattern

# Defer mixture pattern determination to handle symmetric cases
function determine_mixed_pattern_defer(::Type{T}, ::Type{V}) where {T <: AbstractPattern, V <: AbstractPattern}
    first = determine_mixed_pattern(T, V)
    second = determine_mixed_pattern(V, T)
    return determine_mixed_pattern(first, second)
end

# Mixture pattern determination for two ArrayStylePatternVector
Base.BroadcastStyle(::ArrayStylePatternVector{T}, ::ArrayStylePatternVector{V}) where {T <: AbstractPattern, V <: AbstractPattern} = ArrayStylePatternVector{determine_mixed_pattern_defer(T, V)}()

# Broacasting over PatternVector - flattening helpers
flat_index(x, _) = x
flat_index(x::AbstractArray{T, 0}, _) where {T} = x[]
flat_index(x::Base.RefValue, _) = x.x
flat_index(x::PatternVector, ind) = @views @inbounds x[ind]

# Dispatch materialization based on pattern type
function Base.materialize(bc::Base.Broadcast.Broadcasted{ArrayStylePatternVector{P}, Nothing, <:F, <:R}) where {F, R, P <: AbstractPattern{T}} where {T}
    length_first_axes_result, pattern = materialize_pattern(bc)
    return PatternVector(length_first_axes_result, pattern)
end

# Defines the broadcast style for ArrayStylePatternVector and a Tuple broadcast style.
Base.BroadcastStyle(::ArrayStylePatternVector, ::Base.Broadcast.Style{Tuple}) = Broadcast.DefaultArrayStyle{1}()

# Determines the broadcast style when combining ArrayStylePatternVector with a DefaultArrayStyle of any dimension.
function Base.BroadcastStyle(a::ArrayStylePatternVector, ::Broadcast.DefaultArrayStyle{N}) where {N}
    if (N > 0)
        return PatternMixtureArrayStyle{N, Broadcast.DefaultArrayStyle{N}}()
    end
    return a
end

# Determines the broadcast style when combining ArrayStylePatternVector with a general AbstractArrayStyle of any dimension.
# N is Any for Broadcast.ArrayStyle{A}, the style of an array type that does not fix its dimension (Reactant's arrays).
function Base.BroadcastStyle(a::ArrayStylePatternVector, ::T) where {T <: Broadcast.AbstractArrayStyle{N}} where {N}
    if !(N isa Integer) || N > 0
        return PatternMixtureArrayStyle{N, T}()
    end
    return Base.BroadcastStyle(a, Broadcast.DefaultArrayStyle{0}())
end

# Materializes a broadcasted object if its style is ArrayStylePatternVector.
function materialize_if_needed(bc::Base.Broadcast.Broadcasted{T, Nothing, <:F, <:R}) where {T <: ArrayStylePatternVector, F, R}
    return Base.materialize(bc)
end

# Exclude Unknown broadcast style, using the second style as the fallback.
function exclude_unknown_style_if_possible(::Base.Broadcast.Unknown, style_1::V, style_2::U) where {V <: Base.Broadcast.BroadcastStyle, U <: Base.Broadcast.BroadcastStyle}
    Base.BroadcastStyle(style_2, style_1)
end

# Prefer the first style if it is not Unknown.
function exclude_unknown_style_if_possible(first::L, ::V, ::U) where {L <: Base.Broadcast.BroadcastStyle, V <: Base.Broadcast.BroadcastStyle, U <: Base.Broadcast.BroadcastStyle}
    first
end

# Optimization for broadcasting

# Represents a broadcast style that mixes two other broadcast styles.
abstract type AbstractPatternMixtureArrayStyle{N} <: Broadcast.AbstractArrayStyle{N} end

struct PatternMixtureArrayStyle{N, T} <: AbstractPatternMixtureArrayStyle{N}
    # Construct from a single broadcast style.
    function PatternMixtureArrayStyle{N, V}() where {V <: Broadcast.AbstractArrayStyle{N}} where {N}
        return new{N, V}()
    end
    function PatternMixtureArrayStyle{V}() where {V <: Broadcast.AbstractArrayStyle{N}} where {N}
        return new{N, V}()
    end
    # Construct by mixing two broadcast styles, resolving Unknown if possible.
    function PatternMixtureArrayStyle(style_1::V, style_2::U) where {V <: Base.Broadcast.BroadcastStyle, U <: Base.Broadcast.BroadcastStyle}
        style_implied_1 = Base.BroadcastStyle(style_1, style_2)
        style = exclude_unknown_style_if_possible(style_implied_1, style_1, style_2)
        return PatternMixtureArrayStyle{typeof(style)}()
    end
end

# Innermost wrapped style: mixing with some styles (e.g. CuArrayStyle) can nest PatternMixtureArrayStyle.
function get_style(::PatternMixtureArrayStyle{N, T}) where {T, N}
    return unwrap_mixture_style(T())
end
unwrap_mixture_style(style::PatternMixtureArrayStyle) = get_style(style)
unwrap_mixture_style(style) = style

# BroadcastStyle rules for PatternMixtureArrayStyle

# Combine PatternMixtureArrayStyle with a general AbstractArrayStyle.
function Base.BroadcastStyle(a::PatternMixtureArrayStyle, b::Broadcast.AbstractArrayStyle{N}) where {N}
    return PatternMixtureArrayStyle(get_style(a), b)
end

# Combine PatternMixtureArrayStyle with a DefaultArrayStyle.
function Base.BroadcastStyle(a::PatternMixtureArrayStyle, b::Broadcast.DefaultArrayStyle{N}) where {N}
    return PatternMixtureArrayStyle(get_style(a), b)
end

# Combine two PatternMixtureArrayStyle objects by mixing their sub-styles.
function Base.BroadcastStyle(a::PatternMixtureArrayStyle, b::PatternMixtureArrayStyle)
    return PatternMixtureArrayStyle(get_style(a), get_style(b))
end

# A mixed sub-expression stays lazy, so that it fuses with the outer broadcast: only its pure pattern parts are evaluated.
function materialize_if_needed(bc::Base.Broadcast.Broadcasted{PatternMixtureArrayStyle{N, T}, Nothing, <:F, <:R}) where {N, T, F, R}
    return Base.Broadcast.Broadcasted(get_style(bc.style), bc.f, map(materialize_if_needed, bc.args))
end

# The same for a dense sub-expression, which can still contain scalar ones.
function materialize_if_needed(bc::Base.Broadcast.Broadcasted{<:Broadcast.AbstractArrayStyle, Nothing, <:F, <:R}) where {F, R}
    return Base.Broadcast.Broadcasted(bc.style, bc.f, map(materialize_if_needed, bc.args))
end

# Plain arithmetic on scalars is evaluated once, otherwise Broadcast.flatten allocates for every element.
# Only arithmetic: any other function could be impure, like rand(), and it has to stay element by element.
# // too: a Rational literal (1 // 4) was built once per element, gcd included (#31: 4 times the float literal).
const ScalarArithmetic = Union{typeof(+), typeof(-), typeof(*), typeof(/), typeof(^), typeof(//)}
function materialize_if_needed(bc::Base.Broadcast.Broadcasted{S, Nothing, <:ScalarArithmetic, <:R}) where {S <: Broadcast.AbstractArrayStyle{0}, R}
    args = map(materialize_if_needed, bc.args)
    bc_mat = Base.Broadcast.Broadcasted(bc.style, bc.f, args)
    return any(arg -> arg isa Base.Broadcast.Broadcasted, args) ? bc_mat : Base.materialize(bc_mat)
end

# Default: return object unchanged if materialization is not needed.
function materialize_if_needed(bc)
    return bc
end

# Materialize a broadcasted object with PatternMixtureArrayStyle, materializing all arguments as needed.
function Base.materialize(bc::Base.Broadcast.Broadcasted{PatternMixtureArrayStyle{N, T}, Nothing, <:F, <:R}) where {N, T, F, R}
    # map (not broadcast) over the argument tuple: it stays inferable for nested broadcasts
    mat_args = map(materialize_if_needed, bc.args)
    bc_flat = Base.Broadcast.flatten(Base.Broadcast.Broadcasted(get_style(bc.style), bc.f, mat_args))
    return materialize_mixture(bc_flat.style, bc_flat.f, map(mixture_arg, bc_flat.args)...)
end

# Output container of `copy`, used by the callers that instantiate and copy the Broadcasted directly instead of
# going through `materialize` (e.g. the ReverseDiff fallback): it is the one of the wrapped style.
function Base.similar(bc::Base.Broadcast.Broadcasted{<:PatternMixtureArrayStyle}, ::Type{ElType}, dims) where {ElType}
    return similar(Base.Broadcast.Broadcasted(get_style(bc.style), bc.f, bc.args, bc.axes), ElType, dims)
end

# Each argument of the flat broadcast as it enters materialize_mixture: unchanged. A hook for the AD extensions:
# under Mooncake a float range is collected (MooncakeExt, #27), since its rule supports dense arrays and the rule
# Mooncake derives for a range failed on copy(::TwicePrecision).
mixture_arg(x) = x

# Broadcast of a flat function over already materialized arguments (dense arrays, PatternVectors, scalars).
# Single entry point for AD-specific rules (see MooncakeExt).
# Specialized on f and on the arguments (#28): only passed through, they would not be by default, and every mixed
# broadcast would be one dynamic dispatch building its Broadcasted type at run time.
materialize_mixture(style, f::F, args::Vararg{Any, N}) where {F, N} = Base.materialize(Base.Broadcast.Broadcasted(style, f, args))
