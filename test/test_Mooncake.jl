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

# Which rule differentiates a broadcast, seen from outside in the calls of its function: the reverse rule of the
# extension evaluates f on every element once in the forward pass and once per differentiable argument in the pullback,
# there with a dual number in the place of that argument.
const plain_calls, dual_calls = Ref(0), Ref(0)
count_call(::Float64) = (plain_calls[] += 1; nothing)
count_call(_) = (dual_calls[] += 1; nothing)
counted_product(u, v) = (count_call(v); u * v)

@testset "Mooncake mixed broadcast rule: one pass per differentiable argument" begin
    n = 50
    x = rand(n)
    product(a, b, x) = sum(counted_product.(PatternVector(length(x), EvenOddPattern(a, b)), x))
    weighted(x) = sum(counted_product.(PatternVector(length(x), PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1))), x)) # constant weights
    for (f, args, passes) in ((product, (0.3, 0.7, x), 2), (weighted, (x,), 1))
        rule = Mooncake.build_rrule(f, args...)
        plain_calls[] = dual_calls[] = 0
        Mooncake.value_and_gradient!!(rule, f, args...)
        @test (plain_calls[], dual_calls[]) == (passes * n, n)
    end
end

@testset "Mooncake mixed broadcast rule" begin
    mulstrict(u::Float64, v::Float64) = u * v # accepts no dual number: the rule derived by Mooncake
    simpson(n) = PatternVector(n, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1))) # constant weights

    gen(i, n, a, b, c, d) = ifelse(i == 1, a, ifelse(i == n, d, ifelse(isodd(i), c, b)))
    h(u, v, w) = sin(u + v) * w + u^2 / 3
    pv(n, a, b, c, d) = PatternVector(n, PaddedEvenOddPattern(a, b, c, d))
    dv(n, a, b, c, d) = gen.(1:n, n, a, b, c, d)
    cases = (
        ((a, b, c, d, s, x, X) -> sum(pv(length(x), a, b, c, d) .* x), (a, b, c, d, s, x, X) -> sum(dv(length(x), a, b, c, d) .* x)),
        ((a, b, c, d, s, x, X) -> sum(mulstrict.(pv(length(x), a, b, c, d), x)), (a, b, c, d, s, x, X) -> sum(dv(length(x), a, b, c, d) .* x)),
        ((a, b, c, d, s, x, X) -> sum(h.(pv(length(x), a, b, c, d), x, s)), (a, b, c, d, s, x, X) -> sum(h.(dv(length(x), a, b, c, d), x, s))),
        # a literal power: its Refs are constants of the rule; a Ref of a float is differentiable: derived rule
        ((a, b, c, d, s, x, X) -> sum((pv(length(x), a, b, c, d) .* x) .^ 2), (a, b, c, d, s, x, X) -> sum((dv(length(x), a, b, c, d) .* x) .^ 2)),
        ((a, b, c, d, s, x, X) -> sum(pv(length(x), a, b, c, d) .* x .* Ref(s)), (a, b, c, d, s, x, X) -> sum(dv(length(x), a, b, c, d) .* x .* s)),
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
    # mixed precision: derived rule
    product(a, b, c, d, x) = sum(pv(length(x), a, b, c, d) .* x)
    product_ref(a, b, c, d, x) = sum(dv(length(x), a, b, c, d) .* x)
    args32 = (0.3, -1.2, 0.7, 2.1, rand(Float32, 9))
    @test all(mooncake_gradient(product, args32...) .≈ mooncake_gradient(product_ref, args32...))
end

# The reverse pass is made of broadcasts and reductions so that it serves non-Array arrays (e.g. CuArray). A constant
# array with its own broadcast style gives that style to the whole mixed broadcast: the rule runs on the CPU in a style
# other than DefaultArrayStyle, over plain Arrays.
struct GenericArrayStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
GenericArrayStyle{M}(::Val{N}) where {M, N} = GenericArrayStyle{N}()
Base.similar(bc::Base.Broadcast.Broadcasted{GenericArrayStyle{N}}, ::Type{T}) where {N, T} = similar(Array{T}, axes(bc))
struct GenericOnes <: AbstractVector{Int8}
    n::Int
end
Base.size(o::GenericOnes) = (o.n,)
Base.getindex(::GenericOnes, ::Int) = Int8(1)
Base.BroadcastStyle(::Type{GenericOnes}) = GenericArrayStyle{1}()

@testset "Mooncake rule with a non-default broadcast style" begin
    pv(n, a, b, c, d) = PatternVector(n, PaddedEvenOddPattern(a, b, c, d))
    alternating(n) = PatternVector(n, EvenOddPattern(Int8(1), Int8(-1)))
    # o: GenericOnes, or the number 1 for the same broadcast in the default style; sin.(…) makes the cotangent not constant
    cases = (
        (a, b, c, d, s, x, X, o) -> sum(sin.(pv(length(x), a, b, c, d) .* x .* o)),
        (a, b, c, d, s, x, X, o) -> sum(sin.((sin.(pv(length(x), a, b, c, d)) .* x .+ s) .* o)),
        (a, b, c, d, s, x, X, o) -> sum(sin.(X .* pv(length(x), a, b, c, d) .* o)),
        (a, b, c, d, s, x, X, o) -> sum(sin.(X[1:1, :] .* pv(length(x), a, b, c, d) .* o)),
        (a, b, c, d, s, x, X, o) -> sum(sin.((pv(length(x), a, b, c, d) .* x .* o) .^ 2)),
        (a, b, c, d, s, x, X, o) -> sum(sin.(alternating(length(x)) .* x .* o)),
        (a, b, c, d, s, x, X, o) -> sum(sin.((PatternVector(length(x), ZeroPattern(a)) .+ x) .* o)),
    )
    n = 9
    args = (0.3, -1.2, 0.7, 2.1, 0.4, rand(n), rand(n, 3))
    @test Broadcast.combine_styles(alternating(n), args[6], GenericOnes(n)) isa Broadcast.AbstractArrayStyle{1}
    for f in cases
        @test all(mooncake_gradient((xs...) -> f(xs..., GenericOnes(n)), args...) .≈ mooncake_gradient((xs...) -> f(xs..., Int8(1)), args...))
    end
    # the rule, not the one derived by Mooncake
    product(a, b, x) = sum(sin.(counted_product.(PatternVector(length(x), EvenOddPattern(a, b)), x) .* GenericOnes(length(x))))
    rule = Mooncake.build_rrule(product, 0.3, 0.7, args[6])
    plain_calls[] = dual_calls[] = 0
    Mooncake.value_and_gradient!!(rule, product, 0.3, 0.7, args[6])
    @test (plain_calls[], dual_calls[]) == (2n, n)
end

# A fused expression can be too large to inline in the broadcast kernel on NDuals: the rule must still not box the elements
@testset "Mooncake rule allocates per array, not per element" begin
    long_expression(a, b, x) = (p = PatternVector(length(x), EvenOddPattern(a, b)); sum(@. sqrt(abs(p * x) + 1) * tanh(p * x) + a * sin(p * x) * exp(-b * x^2)))
    function allocated_after_compilation(rule, x)
        Mooncake.value_and_gradient!!(rule, long_expression, 0.3, 0.7, x)
        return @allocated Mooncake.value_and_gradient!!(rule, long_expression, 0.3, 0.7, x)
    end
    x = rand(10^4)
    # the rule applies only where the flat function is inferred: on Julia 1.10 that takes flatten_broadcast (152 MB before, #39)
    @test allocated_after_compilation(Mooncake.build_rrule(long_expression, 0.3, 0.7, x), x) < 8 * sizeof(x)
end

# dot of a PatternVector and a dense array: a rule of the extension (the cotangent of the dense array x .* Δ, of the
# pattern values one reduction); other argument types keep the rule derived by Mooncake
@testset "Mooncake rule for dot" begin
    using LinearAlgebra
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
    # a PatternVector argument: the cotangents of the pattern values, reduced in one pass
    eo, x = PatternVector(9, EvenOddPattern(1.0, 2.0)), rand(9)
    gp, gx = mooncake_gradient(dot, eo, x)
    @test all(values(gp.fields.pattern.fields) .≈ (sum(x[1:2:end]), sum(x[2:2:end])))
    @test gx ≈ collect(eo)
    # left to the rule derived by Mooncake: mixed precision, a view (its tangent is not a dense array), complex values, two
    # PatternVectors
    alternate(n, a, b) = PatternVector(n, EvenOddPattern(a, b))
    alternate_ref(n, a, b) = ifelse.(isodd.(1:n), a, b)
    derived_cases = (
        ((a, x) -> dot(alternate(length(x), a, 2a), x), (a, x) -> dot(alternate_ref(length(x), a, 2a), x), (0.5f0, x)),
        ((a, X) -> dot(alternate(size(X, 1), a, 2a), view(X, :, 1)), (a, X) -> dot(alternate_ref(size(X, 1), a, 2a), X[:, 1]), (0.5, rand(9, 2))),
        ((a, z) -> real(dot(alternate(length(z), complex(a), a + 2.0im), z)), (a, z) -> real(sum(conj.(alternate_ref(length(z), complex(a), a + 2.0im)) .* z)), (0.5, rand(ComplexF64, 9))),
        ((a, b) -> dot(alternate(9, a, b), alternate(9, b, b)), (a, b) -> 5 * a * b + 4 * b^2, (0.5, 0.7)),
    )
    for (f, f_ref, args) in derived_cases
        @test all(mooncake_gradient(f, args...) .≈ mooncake_gradient(f_ref, args...))
    end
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

# Forward mode of the mixed broadcasts (#33), against Zygote through DifferentiationInterface (a forward gradient is one
# direction per input), on the cases of the reverse rule. The forward rule of the extension is for device arrays only
# (cuda_tests.jl): on host Arrays Mooncake's own forward mode is faster, and stays in use.
import DifferentiationInterface as DI
@testset "Mooncake forward mode of the mixed broadcasts (#33)" begin
    mulstrict(u::Float64, v::Float64) = u * v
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
        # dot: the forward rule of the extension, on the host too
        p -> ((a, b, c, d, s, x, X) = unpack(p); LinearAlgebra.dot(pv(length(x), a, b, c, d), x)),
        p -> ((a, b, c, d, s, x, X) = unpack(p); LinearAlgebra.dot(x, simpson(length(x))) * s)
    )
    p = vcat([0.3, -1.2, 0.7, 2.1, 0.4], rand(9), rand(36))
    for f in cases
        @test DI.gradient(f, DI.AutoMooncakeForward(), p) ≈ DI.gradient(f, DI.AutoZygote(), p) rtol = 1e-12
    end
    # a function that accepts no dual number (Zygote needs one: its gradient of the plain product is the reference)
    strict(p) = ((a, b, c, d, s, x, X) = unpack(p); sum(mulstrict.(pv(length(x), a, b, c, d), x)))
    @test DI.gradient(strict, DI.AutoMooncakeForward(), p) ≈ DI.gradient(first(cases), DI.AutoZygote(), p) rtol = 1e-12
    # on host Arrays the function of the broadcast gets plain numbers: the rule would call it on dual numbers
    product(p) = ((a, b, c, d, s, x, X) = unpack(p); sum(counted_product.(pv(length(x), a, b, c, d), x)))
    plain_calls[] = dual_calls[] = 0
    DI.pushforward(product, DI.AutoMooncakeForward(), p, (one.(p),))
    @test plain_calls[] > 0 && dual_calls[] == 0
end
