using PatternVectors, Test, Mooncake, Zygote

function mooncake_gradient(f, x...)
    rule = Mooncake.build_rrule(f, x...)
    _, grad = Mooncake.value_and_gradient!!(rule, f, x...)
    return grad[2:end]
end

@testset "Mooncake tangent of PatternVector is structural" begin
    for pattern in (FillPattern(1.0), EvenOddPattern(1.0, 2.0), PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0))
        T_pv = Mooncake.tangent_type(typeof(PatternVector(11, pattern)))
        T_pattern = Mooncake.tangent_type(typeof(pattern))
        @test T_pv == Mooncake.Tangent{@NamedTuple{n::Mooncake.NoTangent, pattern::T_pattern}}
    end
end

@testset "Mooncake PatternVector cotangent" begin
    av = PatternVector(11, PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0))
    f(v) = sum(v .* ones(11))
    rule = Mooncake.build_rrule(f, av)
    _, (_, dav) = Mooncake.value_and_gradient!!(rule, f, av)
    dp = dav.fields.pattern.fields
    @test dp.bound_initial_value ≈ 1.0
    @test dp.value_even ≈ 5.0
    @test dp.value_odd ≈ 4.0
    @test dp.bound_final_value ≈ 1.0
end

N = 11
f_eo(x) = sum(PatternVector(N, EvenOddPattern(x, -8.2 * x)))
f_fill(x) = sum(PatternVector(N, FillPattern(x)))
f_zero(x) = sum(PatternVector(N, FillPattern(x)) .+ PatternVector(N, ZeroPattern(x)))
f_iv(x) = sum(PatternVector(N, InitialValuePattern(x, x)) .+ PatternVector(N, ZeroPattern(x)) .+ PatternVector(N, ZeroPattern(0)))
f_fv(x) = sum(PatternVector(N, FinalValuePattern(x, x)) .+ PatternVector(N, ZeroPattern(x)) .+ PatternVector(N, ZeroPattern(0)))
f_pf(x) = sum(PatternVector(N, PaddedFillPattern(x, x, x)) .+ PatternVector(N, ZeroPattern(x)) .+ PatternVector(N, ZeroPattern(0)))
f_peo(x) = sum(PatternVector(N, PaddedEvenOddPattern(x, -8.2 * x, -5.6 * x, 0.2 * x)))
scalar_f2(x, y, z, k) = sin(x + y) * z * exp(k)
function f_peo_deep(x)
    av = PatternVector(N, PaddedEvenOddPattern(x, -8.2 * x, -5.6 * x, 0.2 * x))
    x1 = ones(N)
    x2 = @. cos(x1)
    x3 = @. cos(x2)
    return sum(@. scalar_f2(av, x1, x2, x3))
end

@testset "Mooncake vs Zygote $name" for (name, f) in (
        "EvenOddPattern" => f_eo,
        "FillPattern" => f_fill,
        "ZeroPattern" => f_zero,
        "InitialValuePattern" => f_iv,
        "FinalValuePattern" => f_fv,
        "PaddedFillPattern" => f_pf,
        "PaddedEvenOddPattern" => f_peo,
        "PaddedEvenOddPattern Deep" => f_peo_deep,
    )
    x = 3.2
    @test mooncake_gradient(f, x)[1] ≈ Zygote.gradient(f, x)[1]
end

@testset "Mooncake PaddedEvenOddPattern multiple inputs" begin
    my_mul(x, y) = x .* y
    f_av(a, b, c, d) = sum(my_mul(PatternVector(10, PaddedEvenOddPattern(a, b, c, d)), ones(10)))
    res = mooncake_gradient(f_av, 0.2, 2.0, -8.2, 0.5)
    @test all(res .≈ (1.0, 4.0, 4.0, 1.0))
end

@testset "Mooncake mixed broadcast rule" begin
    mm = PatternVectors.materialize_mixture
    DS = Base.Broadcast.DefaultArrayStyle{1}
    pvT = typeof(PatternVector(10, PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0)))
    is_prim(sig) = Mooncake.is_primitive(Mooncake.DefaultCtx, Mooncake.ReverseMode, sig, Base.get_world_counter())
    mulstrict(u::Float64, v::Float64) = u * v
    @test is_prim(Tuple{typeof(mm), DS, typeof(*), pvT, Vector{Float64}})
    @test is_prim(Tuple{typeof(mm), DS, typeof(Base.literal_pow), Base.RefValue{typeof(^)}, pvT, Base.RefValue{Val{2}}})
    @test !is_prim(Tuple{typeof(mm), DS, typeof(mulstrict), pvT, Vector{Float64}}) # NDual not accepted: derived rule
    @test !is_prim(Tuple{typeof(mm), DS, typeof(*), pvT, Vector{Float32}})         # mixed precision: derived rule
    @test !is_prim(Tuple{typeof(mm), DS, typeof(*), pvT, Base.RefValue{Float64}})   # differentiable Ref: derived rule
    simpson(n) = PatternVector(n, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1))) # constant weights
    @test is_prim(Tuple{typeof(mm), DS, typeof(*), typeof(simpson(10)), Vector{Float64}})

    gen(i, n, a, b, c, d) = ifelse(i == 1, a, ifelse(i == n, d, ifelse(isodd(i), c, b)))
    h(u, v, w) = sin(u + v) * w + u^2 / 3
    pv(n, a, b, c, d) = PatternVector(n, PaddedEvenOddPattern(a, b, c, d))
    dv(n, a, b, c, d) = gen.(1:n, n, a, b, c, d)
    cases = (
        ((a, b, c, d, s, x, X) -> sum(pv(length(x), a, b, c, d) .* x), (a, b, c, d, s, x, X) -> sum(dv(length(x), a, b, c, d) .* x)),
        ((a, b, c, d, s, x, X) -> sum(mulstrict.(pv(length(x), a, b, c, d), x)), (a, b, c, d, s, x, X) -> sum(dv(length(x), a, b, c, d) .* x)),
        ((a, b, c, d, s, x, X) -> sum(h.(pv(length(x), a, b, c, d), x, s)), (a, b, c, d, s, x, X) -> sum(h.(dv(length(x), a, b, c, d), x, s))),
        ((a, b, c, d, s, x, X) -> (p1 = PatternVector(length(x), EvenOddPattern(a, b)); p2 = PatternVector(length(x), FillPattern(d)); sum(@. exp(p1 * c) * sin(x)^2 + x * p2)),
         (a, b, c, d, s, x, X) -> (r = 1:length(x); sum(@. exp(ifelse(isodd(r), a, b) * c) * sin(x)^2 + x * d))),
        ((a, b, c, d, s, x, X) -> sum(X .* pv(size(X, 1), a, b, c, d) .+ s), (a, b, c, d, s, x, X) -> sum(X .* dv(size(X, 1), a, b, c, d) .+ s)),
        ((a, b, c, d, s, x, X) -> sum(X[1:1, :] .* pv(size(X, 1), a, b, c, d)), (a, b, c, d, s, x, X) -> sum(X[1:1, :] .* dv(size(X, 1), a, b, c, d))),
        ((a, b, c, d, s, x, X) -> sum(PatternVector(1, FillPattern(a)) .* x), (a, b, c, d, s, x, X) -> sum(a .* x)),
        ((a, b, c, d, s, x, X) -> s / 3 * sum(simpson(length(x)) .* x), (a, b, c, d, s, x, X) -> s / 3 * sum(collect(simpson(length(x))) .* x)),
        # a ZeroPattern has no differentiable field: the PatternVector is a constant of the rule
        ((a, b, c, d, s, x, X) -> sum(PatternVector(length(x), ZeroPattern(a)) .* x .+ PatternVector(length(x), FillPattern(b)) .* x), (a, b, c, d, s, x, X) -> sum(b .* x)),
    )
    args = (0.3, -1.2, 0.7, 2.1, 0.4, rand(9), rand(9, 4))
    for (f_pv, f_ref) in cases
        @test all(mooncake_gradient(f_pv, args...) .≈ mooncake_gradient(f_ref, args...))
    end
end

# The reverse pass is made of broadcasts and reductions so that it serves non-Array arrays (e.g. CuArray).
# A broadcast style other than DefaultArrayStyle over plain Arrays exercises it on CPU through rrule!! itself.
struct GenericArrayStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
Base.similar(bc::Base.Broadcast.Broadcasted{GenericArrayStyle{N}}, ::Type{T}) where {N, T} = similar(Array{T}, axes(bc))

@testset "Mooncake rule with a non-default broadcast style" begin
    numbers(r::Mooncake.RData) = numbers(r.data)
    numbers(r::Union{Tuple, NamedTuple}) = reduce(vcat, map(numbers, collect(r)); init = Float64[])
    numbers(r::Number) = [r]
    numbers(::Mooncake.NoRData) = Float64[]
    function run_rule(style, f, xs...)
        args = map(Mooncake.zero_fcodual, xs)
        y, pb = Mooncake.rrule!!(Mooncake.zero_fcodual(PatternVectors.materialize_mixture), Mooncake.zero_fcodual(style), Mooncake.zero_fcodual(f), args...)
        dy = Mooncake.tangent(y)
        dy .= reshape(range(0.5, 1.5; length = length(dy)), size(dy))
        return copy(Mooncake.primal(y)), numbers(pb(Mooncake.NoRData())), map(Mooncake.tangent, args)
    end
    n = 9
    pv = PatternVector(n, PaddedEvenOddPattern(0.3, -1.2, 0.7, 2.1))
    cases = (
        (*, (pv, rand(n))),
        ((u, v, w) -> sin(u) * v + w, (pv, rand(n), 0.4)),
        (*, (rand(n, 3), pv)),
        (*, (rand(1, 3), pv)),
        (Base.literal_pow, (Ref(^), pv, Ref(Val(2)))),
        (*, (PatternVector(n, EvenOddPattern(Int8(1), Int8(-1))), rand(n))),
        (+, (PatternVector(n, ZeroPattern(1.0)), rand(n))),
    )
    for (f, xs) in cases
        N = maximum(x -> x isa AbstractArray ? ndims(x) : 0, xs)
        y_generic, r_generic, d_generic = run_rule(GenericArrayStyle{N}(), f, xs...)
        y_default, r_default, d_default = run_rule(Base.Broadcast.DefaultArrayStyle{N}(), f, xs...)
        @test y_generic ≈ y_default
        @test r_generic ≈ r_default
        for (a, b) in zip(d_generic, d_default)
            a isa Array && @test a ≈ b
        end
    end
end

# A fused expression can be too large to inline in the broadcast kernel on NDuals: the rule must still not box the elements
@testset "Mooncake rule allocates per array, not per element" begin
    long_expression(a, b, x) = (p = PatternVector(length(x), EvenOddPattern(a, b)); sum(@. sqrt(abs(p * x) + 1) * tanh(p * x) + a * sin(p * x) * exp(-b * x^2)))
    function allocated_after_compilation(rule, x)
        Mooncake.value_and_gradient!!(rule, long_expression, 0.3, 0.7, x)
        return @allocated Mooncake.value_and_gradient!!(rule, long_expression, 0.3, 0.7, x)
    end
    x = rand(10^4)
    # Julia 1.10 cannot infer the return type of Broadcast.flatten's nested closures for this expression (Any), so
    # mixture_supported is false and Mooncake derives the broadcast per element (152 MB; gradients still right, #39)
    @test allocated_after_compilation(Mooncake.build_rrule(long_expression, 0.3, 0.7, x), x) < 8 * sizeof(x) broken = VERSION < v"1.11"
end

# dot of a PatternVector and a dense array: a rule on pattern_dot (the cotangent of the dense array x .* Δ, of the
# pattern values one reduction); other argument types keep the rule derived by Mooncake
@testset "Mooncake rule for dot" begin
    using LinearAlgebra
    pd = PatternVectors.pattern_dot
    is_prim(sig) = Mooncake.is_primitive(Mooncake.DefaultCtx, Mooncake.ReverseMode, sig, Base.get_world_counter())
    eo, eo32 = PatternVector(9, EvenOddPattern(1.0, 2.0)), PatternVector(9, EvenOddPattern(1.0f0, 2.0f0))
    simpson = PatternVector(9, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1)))
    @test is_prim(Tuple{typeof(pd), typeof(eo), Vector{Float64}})
    @test is_prim(Tuple{typeof(pd), typeof(simpson), Vector{Float64}})             # constant weights
    @test !is_prim(Tuple{typeof(pd), typeof(eo32), Vector{Float64}})               # mixed precision: derived rule
    @test !is_prim(Tuple{typeof(pd), typeof(eo), typeof(view(rand(9, 2), :, 1))}) # not a dense tangent: derived rule
    @test !is_prim(Tuple{typeof(pd), typeof(PatternVector(9, EvenOddPattern(1.0im, 2.0 + 0.0im))), Vector{ComplexF64}}) # complex
    @test !is_prim(Tuple{typeof(pd), typeof(eo), typeof(eo)})                      # two PatternVectors

    gen(i, n, a, b, c, d) = ifelse(i == 1, a, ifelse(i == n, d, ifelse(isodd(i), c, b)))
    pv(n, a, b, c, d) = PatternVector(n, PaddedEvenOddPattern(a, b, c, d))
    dv(n, a, b, c, d) = gen.(1:n, n, a, b, c, d)
    simpson_n(n) = PatternVector(n, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1)))
    cases = (
        ((a, b, c, d, x) -> dot(pv(length(x), a, b, c, d), exp.(x)), (a, b, c, d, x) -> dot(dv(length(x), a, b, c, d), exp.(x))),
        ((a, b, c, d, x) -> dot(sin.(x), pv(length(x), a, b, c, d)), (a, b, c, d, x) -> dot(sin.(x), dv(length(x), a, b, c, d))),
        ((a, b, c, d, x) -> a * dot(simpson_n(length(x)), x .^ 2), (a, b, c, d, x) -> a * dot(collect(simpson_n(length(x))), x .^ 2)),
        ((a, b, c, d, x) -> dot(PatternVector(length(x), EvenOddPattern(a, b)), x) + dot(x, PatternVector(length(x), FillPattern(c))), (a, b, c, d, x) -> dot(ifelse.(isodd.(1:length(x)), a, b), x) + c * sum(x)),
        ((a, b, c, d, x) -> dot(PatternVector(length(x), InitialValuePattern(a, b)), x .* d), (a, b, c, d, x) -> dot(ifelse.(1:length(x) .== 1, a, b), x .* d)),
    )
    for n in (8, 9), (f_pv, f_ref) in cases
        args = (0.3, -1.2, 0.7, 2.1, rand(n))
        v, g = Mooncake.value_and_gradient!!(Mooncake.build_rrule(f_pv, args...), f_pv, args...)
        v_ref, g_ref = Mooncake.value_and_gradient!!(Mooncake.build_rrule(f_ref, args...), f_ref, args...)
        @test v ≈ v_ref
        @test all(g[2:end] .≈ g_ref[2:end])
    end
    # the rule itself on a PatternVector argument: the cotangents of the pattern values, reduced in one pass
    x = rand(9)
    _, (_, gp, gx) = Mooncake.value_and_gradient!!(Mooncake.build_rrule(pd, eo, x), pd, eo, x)
    @test all(values(gp.fields.pattern.fields) .≈ (sum(x[1:2:end]), sum(x[2:2:end])))
    @test gx ≈ collect(eo)
end

# A float range in a mixed broadcast (#27): the rule Mooncake derived failed on copy(::TwicePrecision), depending on
# what had been compiled before. Under Mooncake the range is collected (mixture_arg); against the same broadcast on
# the collected range, in an order that failed before.
@testset "Mooncake mixed broadcast with a float range (#27)" begin
    w = PatternVector(11, PaddedFillPattern(Int8(1), Int8(2), Int8(1)))
    weighted(x) = (z = range(-x[1], x[2], length = 11); sum(collect(w .* exp.(z) .* (step(z) / 2))))
    plain(x) = (z = range(-x[1], x[2], length = 11); sum(collect(w .* exp.(z))))
    weighted_ref(x) = (z = range(-x[1], x[2], length = 11); sum(collect(collect(w) .* exp.(collect(z)) .* (step(z) / 2))))
    plain_ref(x) = (z = range(-x[1], x[2], length = 11); sum(collect(collect(w) .* exp.(collect(z)))))
    x = [0.9, 1.9]
    for (f, f_ref) in ((weighted, weighted_ref), (plain, plain_ref), (weighted, weighted_ref))
        @test mooncake_gradient(f, x)[1] ≈ mooncake_gradient(f_ref, x)[1] rtol = 1e-13
    end
end

# The forward rule of the mixed broadcasts (#33): one fused pass with every differentiable argument seeded by its
# tangent. Against Zygote through DifferentiationInterface (a forward gradient is one direction per input), on the cases of
# the reverse rule, and the primitive declared for the same signatures (all arguments seeded at once).
import DifferentiationInterface as DI
@testset "Mooncake forward rule of the mixed broadcasts (#33)" begin
    mm = PatternVectors.materialize_mixture
    DS = Base.Broadcast.DefaultArrayStyle{1}
    pvT = typeof(PatternVector(10, PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0)))
    is_fwd(sig) = Mooncake.is_primitive(Mooncake.DefaultCtx, Mooncake.ForwardMode, sig, Base.get_world_counter())
    mulstrict(u::Float64, v::Float64) = u * v
    # host Arrays keep Mooncake's own forward mode (faster there): the rule is for device arrays (cuda_tests.jl)
    @test !is_fwd(Tuple{typeof(mm), DS, typeof(*), pvT, Vector{Float64}})
    @test !is_fwd(Tuple{typeof(mm), DS, typeof(mulstrict), pvT, Vector{Float64}})
    h(u, v, w) = sin(u + v) * w + u^2 / 3
    pv(n, a, b, c, d) = PatternVector(n, PaddedEvenOddPattern(a, b, c, d))
    simpson(n) = PatternVector(n, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1)))
    unpack(p) = (p[1], p[2], p[3], p[4], p[5], reshape(p[6:14], 9), reshape(p[15:end], 9, 4))
    cases = (
        p -> ((a, b, c, d, s, x, X) = unpack(p); sum(pv(length(x), a, b, c, d) .* x)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); sum(h.(pv(length(x), a, b, c, d), x, s))),
        p -> ((a, b, c, d, s, x, X) = unpack(p); p1 = PatternVector(length(x), EvenOddPattern(a, b)); p2 = PatternVector(length(x), FillPattern(d)); sum(@. exp(p1 * c) * sin(x)^2 + x * p2)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); sum(X .* pv(size(X, 1), a, b, c, d) .+ s)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); sum(PatternVector(1, FillPattern(a)) .* x)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); s / 3 * sum(simpson(length(x)) .* x)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); sum(PatternVector(length(x), ZeroPattern(a)) .* x .+ PatternVector(length(x), FillPattern(b)) .* x)),
        # dot reaches pattern_dot, which has a reverse rule only: Mooncake's own forward mode differentiates it
        p -> ((a, b, c, d, s, x, X) = unpack(p); LinearAlgebra.dot(pv(length(x), a, b, c, d), x)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); LinearAlgebra.dot(x, simpson(length(x))) * s)
    )
    p = vcat([0.3, -1.2, 0.7, 2.1, 0.4], rand(9), rand(36))
    for f in cases
        @test DI.gradient(f, DI.AutoMooncakeForward(), p) ≈ DI.gradient(f, DI.AutoZygote(), p) rtol = 1e-12
    end
end
