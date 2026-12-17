module MooncakeExt

using PatternVectors, Mooncake
using PatternVectors: materialize_mixture, mixture_arg
using Mooncake: CoDual, Dual, NoRData, NoTangent, DefaultCtx, ForwardMode, ReverseMode, primal, tangent, tangent_type, zero_tangent, zero_rdata, rdata, primal_to_tangent!!
using Mooncake.Nfwd: NDual
using Base: IEEEFloat
using Base.Broadcast: Broadcasted, instantiate

# Mooncake derives a structural tangent for PatternVector, Tangent{(n = NoTangent, pattern = Tangent{pattern fields})},
# so PatternVector-only code needs no rule. The ChainRulesCore rrules must NOT be imported with @from_rrule:
# their pullbacks expect an array-like cotangent and would make Mooncake materialize it.
#
# Rule for mixed broadcasts (PatternVectors with dense arrays, e.g. `w .* x`), hooked on `materialize_mixture`.
# The forward pass is the broadcast itself and stores nothing. The pullback makes one fused pass per differentiable
# argument, evaluating `f` again with that argument seeded as an NDual, so cheap functions such as `w .* x` cost
# little more than the broadcast. The passes are broadcasts and reductions: they run on any array type (e.g. CuArray).
# Unsupported signatures fall back to the rule derived by Mooncake.

# A float range in a mixed broadcast (`w .* exp.(range(a, b, length = n))`) enters the rule below as a dense vector:
# the rule has no role for it, and the rule Mooncake derived instead failed on copy(::TwicePrecision), or not,
# depending on what had been compiled before (#27). Mooncake differentiates `collect` of a range itself.
Mooncake.@mooncake_overlay mixture_arg(x::AbstractRange{<:IEEEFloat}) = collect(x)

# How an argument of the broadcast is differentiated. Foldable: constant at compile time in the pullback.
Base.@assume_effects :foldable function arg_role(::Type{A}) where {A}
    (tangent_type(A) == NoTangent || (A <: Base.RefValue && tangent_type(eltype(A)) == NoTangent)) && return :const
    (A <: AbstractArray{<:IEEEFloat} && tangent_type(A) == A) && return :dense # e.g. Array, CuArray
    A <: IEEEFloat && return :scalar
    (A <: PatternVector{<:IEEEFloat} && all(==(eltype(A)), fieldtypes(fieldtype(A, :pattern)))) && return :pattern
    return :unsupported
end

# The signatures both rules take: one float type T, which f keeps on primals, and an NDual seeded in any differentiable
# argument (one at a time for the reverse rule, all at once for the forward rule) propagated to the result.
function mixture_supported(::Type{Sig}, all_at_once::Bool) where {Sig}
    isconcretetype(Sig) || return false
    _, S, F, Xs... = fieldtypes(Sig)
    (S <: Broadcast.AbstractArrayStyle && Base.issingletontype(F) && tangent_type(F) == NoTangent) || return false
    roles = map(arg_role, Xs)
    (:unsupported in roles || all(==(:const), roles)) && return false
    elts = map(eltype, Xs)
    T = elts[findfirst(!=(:const), roles)]
    all(k -> roles[k] === :const || elts[k] == T, eachindex(Xs)) || return false
    returns(E, R) = Core.Compiler.return_type(F.instance, Tuple{E...}) === R
    returns(elts, T) || return false
    all_at_once && return returns(ntuple(k -> roles[k] === :const ? elts[k] : NDual{T, 1}, length(Xs)), NDual{T, 1})
    return all(k -> roles[k] === :const || returns(Base.setindex(elts, NDual{T, 1}, k), NDual{T, 1}), eachindex(Xs))
end
Mooncake._is_primitive(::Type{DefaultCtx}, ::Type{<:ReverseMode}, ::Type{Sig}) where {Sig <: Tuple{typeof(materialize_mixture), Vararg}} = mixture_supported(Sig, false)

function Mooncake.rrule!!(::CoDual{typeof(materialize_mixture)}, style::CoDual, f::CoDual, args::Vararg{CoDual, M}) where {M}
    s, fn, xs = primal(style), primal(f), map(primal, args)
    y = materialize_mixture(s, fn, xs...)
    dy = zero(y)
    function materialize_mixture_pb(::NoRData)
        # elementwise cotangent of the k-th argument, dy .* ∂y/∂x_k: lazy, computed by the pass that consumes it
        Δ(k) = instantiate(Broadcasted(s, Partial(k, fn), (dy, xs...)))
        rdatas = map((dx, x, k) -> cotangent!(Val(arg_role(typeof(x))), dx, x, Δ(k)), map(tangent, args), xs, ntuple(Val, Val(M)))
        return (NoRData(), NoRData(), NoRData(), rdatas...)
    end
    return CoDual(y, dy), materialize_mixture_pb
end

# Forward rule for the same broadcasts (#33): Mooncake's own forward mode on a device broadcast threads its partials
# through GPU arrays and float scalars only, so a PatternVector argument failed there. One fused pass evaluates f with
# every differentiable argument seeded as an NDual whose partial is its tangent: the value and the directional
# derivative Σ_k ∂f/∂x_k ẋ_k together. The tangent of a PatternVector, whose elements are its pattern fields, is the
# PatternVector of the field tangents (same n and pattern type), so it broadcasts as the elementwise tangent.
# Device arrays only: on host Arrays Mooncake's own forward mode works and stays fused, while the rule materializes the
# NDuals and splits them, 1.2-2.7x slower on the CPU (2026-12-17, #33).
function Mooncake._is_primitive(::Type{DefaultCtx}, ::Type{<:ForwardMode}, ::Type{Sig}) where {Sig <: Tuple{typeof(materialize_mixture), Vararg}}
    mixture_supported(Sig, true) || return false
    _, _, _, Xs... = fieldtypes(Sig)
    return any(X -> X <: AbstractArray && !(X <: Array) && arg_role(X) === :dense, Xs)
end

function Mooncake.frule!!(::Dual{typeof(materialize_mixture)}, style::Dual, f::Dual, args::Vararg{Dual, M}) where {M}
    s, fn, xs = primal(style), primal(f), map(primal, args)
    roles = map(x -> arg_role(typeof(x)), xs)
    # for a constant argument its primal again, which the kernel ignores (a broadcast argument cannot be a NoTangent)
    ts = map((x, d, r) -> elementwise_tangent(Val(r), x, tangent(d)), xs, args, roles)
    z = Base.materialize(Broadcasted(s, Directional{roles}(fn), (xs..., ts...)))
    return Dual(map(v -> v.value, z), map(v -> v.partials[1], z))
end
elementwise_tangent(::Val{:const}, x, t) = x
elementwise_tangent(::Val{:scalar}, x, t) = t
elementwise_tangent(::Val{:dense}, x, t) = t
elementwise_tangent(::Val{:pattern}, x::PatternVector{T, P}, t) where {T, P} = PatternVector(x.n, Base.typename(P).wrapper(values(t.fields.pattern.fields)...))

# f at one element with the differentiable arguments seeded by their tangents; roles is a type parameter, so the
# choice per argument is resolved at compile time. Inlined, as Partial below.
struct Directional{roles, F}
    f::F
end
Directional{roles}(f::F) where {roles, F} = Directional{roles, F}(f)
@inline function (d::Directional{roles})(vals::Vararg{Any, M2}) where {roles, M2}
    N = length(roles)
    return d.f(ntuple(k -> roles[k] === :const ? vals[k] : NDual(vals[k], (vals[N+k],)), Val(N))...)
end

# Δ * ∂f/∂x_k at one element: f evaluated with its k-th argument seeded as an NDual. Inlined: a call through varargs
# boxes the elements, so a fused expression too large for the inliner would allocate per element.
struct Partial{k, F}
    f::F
end
Partial(::Val{k}, f::F) where {k, F} = Partial{k, F}(f)
@inline (p::Partial{k})(Δ, vals::Vararg{Any, M}) where {k, M} = Δ * p.f(Base.setindex(vals, NDual(vals[k], (one(vals[k]),)), k)...).partials[1]

# Accumulates the cotangent Δ (lazy, shaped like the output) of argument x into its fdata dx and returns its rdata
cotangent!(::Val{:const}, dx, x, Δ) = zero_rdata(x)
cotangent!(::Val{:scalar}, dx, x, Δ) = sum(Δ)
cotangent!(::Val{:dense}, dx, x, Δ) = (dx .+= unbroadcast(x, Δ); NoRData())
function cotangent!(::Val{:pattern}, dx, x::PatternVector{T, P}, Δ) where {T, P}
    # The elements of a PatternVector whose fields are NDuals seeded per field carry their derivatives w.r.t. the
    # fields (for any pattern): one reduction gives all field cotangents. PatternVector is immutable, so they are
    # returned as rdata, converted by Mooncake from a PatternVector holding them.
    F, wrap = fieldcount(P), Base.typename(P).wrapper
    jac = PatternVector(x.n, wrap(ntuple(j -> NDual(getfield(x.pattern, j), ntuple(i -> T(i == j), Val(F))), Val(F))...))
    dfields = sum(instantiate(Broadcasted(Δ.style, *, (Δ, jac)))).partials
    return rdata(primal_to_tangent!!(zero_tangent(x), PatternVector(x.n, wrap(dfields...))))
end

# Sums Δ over the dimensions along which x was broadcast
function unbroadcast(x, Δ)
    size(x) == size(Δ) && return Δ
    dims = Tuple(d for (d, len) in enumerate(size(Δ)) if size(x, d) == 1 && len != 1)
    return reshape(sum(Base.materialize(Δ); dims), size(x))
end

# Rule for dot(PatternVector, dense array), hooked on pattern_dot (dot of a dense array and a PatternVector reaches it
# too). Without it Mooncake differentiates the lazy reduction of pattern_dot element by element: slower on CPU, and it
# cannot differentiate GPUArrays' mapreduce. The cotangent of the dense array is x .* Δ, one broadcast; that of the
# pattern values the reduction of cotangent! with the elementwise cotangent y .* Δ. Real floats only (no conj);
# constant weights (integer patterns, e.g. Simpson's) get no cotangent.
function dot_supported(::Type{Sig}) where {Sig}
    isconcretetype(Sig) || return false
    _, X, Y = fieldtypes(Sig)
    (X <: PatternVector && arg_role(Y) === :dense) || return false
    role = arg_role(X)
    return role === :const || (role === :pattern && eltype(X) == eltype(Y))
end
Mooncake._is_primitive(::Type{DefaultCtx}, ::Type{<:ReverseMode}, ::Type{Sig}) where {Sig <: Tuple{typeof(PatternVectors.pattern_dot), Any, Any}} = dot_supported(Sig)

function Mooncake.rrule!!(::CoDual{typeof(PatternVectors.pattern_dot)}, x::CoDual, y::CoDual)
    xp, yp = primal(x), primal(y)
    dy = tangent(y)
    function pattern_dot_pb(Δ)
        dy .+= xp .* Δ
        rx = cotangent!(Val(arg_role(typeof(xp))), nothing, xp, instantiate(Broadcasted(Base.Broadcast.BroadcastStyle(typeof(yp)), *, (yp, Δ))))
        return NoRData(), rx, NoRData()
    end
    return Mooncake.zero_fcodual(PatternVectors.pattern_dot(xp, yp)), pattern_dot_pb
end

# Forward mode (#33): dot is bilinear, its tangent pattern_dot(x, ẏ) + pattern_dot(ẋ, y), ẋ the PatternVector of the
# field tangents as in the forward rule of the mixed broadcasts. Two pattern_dots: on the device GPUArrays' mapreduce
# runs them on the values, where Mooncake's own forward mode refused the PatternVector in the device broadcast.
Mooncake._is_primitive(::Type{DefaultCtx}, ::Type{<:ForwardMode}, ::Type{Sig}) where {Sig <: Tuple{typeof(PatternVectors.pattern_dot), Any, Any}} = dot_supported(Sig)
function Mooncake.frule!!(::Dual{typeof(PatternVectors.pattern_dot)}, x::Dual, y::Dual)
    xp, yp = primal(x), primal(y)
    dz = PatternVectors.pattern_dot(xp, tangent(y))
    if arg_role(typeof(xp)) === :pattern
        dz += PatternVectors.pattern_dot(elementwise_tangent(Val(:pattern), xp, tangent(x)), yp)
    end
    return Dual(PatternVectors.pattern_dot(xp, yp), dz)
end

end
