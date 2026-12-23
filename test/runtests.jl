using PatternVectors
using Test, Dates, LazyArrays, SparseArrays
include("context.jl")

struct ZeroDimensionalVector{T} <: AbstractArray{T, 0}
    value::T
    function ZeroDimensionalVector(value::T) where {T}
        return new{T}(value)
    end
end

### Implementation of the array interface
Base.size(::ZeroDimensionalVector) = ()

function Base.getindex(x::ZeroDimensionalVector, ind::Int)
    throw(BoundsError(x, ind))
end
function Base.getindex(A::ZeroDimensionalVector)
    return A.value
end

# IO
Base.showarg(io::IO, A::ZeroDimensionalVector, _) = print(io, typeof(A))

# Broacasting relation against other arrays
struct ArrayStyleZeroDimVector <: Broadcast.AbstractArrayStyle{0} end
Base.BroadcastStyle(::Type{<:ZeroDimensionalVector{T}}) where {T} = ArrayStyleZeroDimVector()
Base.BroadcastStyle(::ArrayStyleZeroDimVector, b::Base.Broadcast.Style{Tuple}) = b
function Base.BroadcastStyle(::ArrayStyleZeroDimVector, b::Broadcast.AbstractArrayStyle{N}) where {N}
    return b
end
function Base.BroadcastStyle(::ArrayStyleZeroDimVector, b::Broadcast.DefaultArrayStyle{N}) where {N}
    return b
end

const AlternateVector_test{T} = PatternVector{T, EvenOddPattern{T}};
const AlternatePaddedVector_test{T} = PatternVector{T, PaddedEvenOddPattern{T}};

@testset "EvenOddPattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(1, EvenOddPattern(0, 0))
    @test length(PatternVector(2, EvenOddPattern(0, 0))) == 2
    N = 11

    av = PatternVector(N, EvenOddPattern(-2.0, 3.0))
    @test av[1] == -2.0
    @test av[2] == 3.0
    @test av[end] == -2.0
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test typeof(av[1:2]) <: AlternateVector_test
    @test typeof(av[:]) <: AlternateVector_test
    @test typeof(1 .+ av) <: AlternateVector_test
    @test typeof(av .+ 1) <: AlternateVector_test
    @test typeof(sin.(av)) <: AlternateVector_test
    @test !(typeof(av .+ tuple(ones(N)...)) <: AlternateVector_test)
    @test !(typeof(tuple(ones(N)...) .+ av) <: AlternateVector_test)
    @test typeof(@. sin(av) * av + 1 + av) <: AlternateVector_test
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: AlternateVector_test
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: AlternateVector_test
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: AlternateVector_test
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: AlternateVector_test
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    @test sum(av) ≈ sum(av_c)
    av_d = PatternVector(N, EvenOddPattern(Dates.Date(1992, 1, 1), Dates.Date(1992, 10, 1)))
    av_d_1 = collect(av_d)
    one_day = Dates.Day(1)
    res_av_with_ref = @. av_d + one_day
    @test all(@. res_av_with_ref == av_d_1 + one_day)
    #test sparse
    sparse_p = spzeros(Float64, N)
    sparse_p[1] = 4.0
    @test typeof(sin.(av .* sparse_p)) <: typeof(sparse_p)
    #test lazy arrays
    D = LazyArray(@~ exp.(1:N))
    D_c = collect(D)
    res_mul_lazy_1 = D .* av
    res_mul_lazy_2 = av .* D
    res_mul = av_c .* D_c
    @test all(@. res_mul_lazy_1 ≈ res_mul)
    @test all(@. res_mul_lazy_2 ≈ res_mul)

    x_zero_dim = ZeroDimensionalVector(1)
    res_lazy_1_zero_dim = x_zero_dim .* av
    res_lazy_2_zero_dim = av .* x_zero_dim
    @test all(@. res_lazy_1_zero_dim ≈ res_lazy_2_zero_dim)

    x_zero_dim_r = Array{Float64, 0}(undef)
    x_zero_dim_r .= 0
    res_zero_d_r = @. x_zero_dim_r * av
    res_zero_d = @. x_zero_dim_r * av_c
    @test all(@. res_zero_d ≈ res_zero_d_r)

    av_int = PatternVector(N, EvenOddPattern(-2, 3))
    @test all(@. exp(av) + av_int ≈ exp(av_c) + av_int)
    @test all(@. exp(av) + av_int ≈ av_int + exp(av))
    @test all(@. av + av_int ≈ av_int + av)
end

@testset "FillPattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(0, FillPattern(0))
    @test length(PatternVector(1, FillPattern(0))) == 1
    N = 11
    val = 10.0
    av = PatternVector(N, FillPattern(val))
    @test av[1] == val
    @test av[2] == val
    @test av[end] == val
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test sum(av) ≈ sum(av_c)
    @test typeof(av[1:2]) <: PatternVector
    @test typeof(av[:]) <: PatternVector
    @test typeof(1 .+ av) <: PatternVector
    @test typeof(av .+ 1) <: PatternVector
    @test typeof(sin.(av)) <: PatternVector
    @test !(typeof(av .+ tuple(ones(N)...)) <: PatternVector)
    @test !(typeof(tuple(ones(N)...) .+ av) <: PatternVector)
    @test typeof(@. sin(av) * av + 1 + av) <: PatternVector
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: PatternVector
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: PatternVector
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    @test typeof((PatternVector(N, FillPattern(0.0f0)) .+ av).pattern) <: FillPattern
end
@testset "ZeroPattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(0, ZeroPattern(0))
    @test length(PatternVector(1, ZeroPattern(0))) == 1
    N = 11
    val = 0.0
    av = PatternVector(N, ZeroPattern(0.0))
    @test av[1] == val
    @test av[2] == val
    @test av[end] == val
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test sum(av) ≈ sum(av_c)
    @test typeof(av[1:2]) <: PatternVector
    @test typeof(av[:]) <: PatternVector
    @test typeof(1 .+ av) <: PatternVector
    @test typeof(av .+ 1) <: PatternVector
    @test typeof(sin.(av)) <: PatternVector
    @test !(typeof(av .+ tuple(ones(N)...)) <: PatternVector)
    @test !(typeof(tuple(ones(N)...) .+ av) <: PatternVector)
    @test typeof(@. sin(av) * av + 1 + av) <: PatternVector
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: PatternVector
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: PatternVector
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    av2 = PatternVector(N, FillPattern(val))
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
    @test typeof((PatternVector(N, ZeroPattern(0.0f0)) .+ av).pattern) <: FillPattern
end
@testset "InitialValuePattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(1, InitialValuePattern(0, 0))
    @test length(PatternVector(2, InitialValuePattern(0, 0))) == 2
    N = 11
    val = 0.0
    av = PatternVector(N, InitialValuePattern(val, val + 1))
    av33 = PatternVector(N, InitialValuePattern(0, 1))
    @test av[1] == val
    @test av[2] == val + 1
    @test av[end] == val + 1
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test sum(av) ≈ sum(av_c)
    @test typeof(av[1:2]) <: PatternVector
    @test typeof(av[:]) <: PatternVector
    @test typeof(1 .+ av) <: PatternVector
    @test typeof(av .+ 1) <: PatternVector
    @test typeof(sin.(av)) <: PatternVector
    @test !(typeof(av .+ tuple(ones(N)...)) <: PatternVector)
    @test !(typeof(tuple(ones(N)...) .+ av) <: PatternVector)
    @test typeof(@. sin(av) * av + 1 + av) <: PatternVector
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: PatternVector
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: PatternVector
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    av2 = PatternVector(N, FillPattern(val))
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
    @test typeof((av2 .+ av).pattern) <: InitialValuePattern
    @test typeof((av33 .+ av).pattern) <: InitialValuePattern
    @test typeof((PatternVector(N, ZeroPattern(val)) .+ av).pattern) <: InitialValuePattern

    pattern_eo = EvenOddPattern(0, 0)
    vec2 = PatternVector(N, pattern_eo)
    res = @. vec2 + av
    @test typeof(res.pattern) <: PaddedEvenOddPattern
    @test typeof((res .+ av).pattern) <: PaddedEvenOddPattern
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
end

@testset "FinalValuePattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(1, FinalValuePattern(0, 0))
    @test length(PatternVector(2, FinalValuePattern(0, 0))) == 2
    N = 11
    val = 0.0
    av = PatternVector(N, FinalValuePattern(val, val + 1))
    av33 = PatternVector(N, FinalValuePattern(0, 1))
    @test av[1] == val
    @test av[2] == val
    @test av[end] == val + 1
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test sum(av) ≈ sum(av_c)
    @test typeof(av[1:2]) <: PatternVector
    @test typeof(av[:]) <: PatternVector
    @test typeof(1 .+ av) <: PatternVector
    @test typeof(av .+ 1) <: PatternVector
    @test typeof(sin.(av)) <: PatternVector
    @test !(typeof(av .+ tuple(ones(N)...)) <: PatternVector)
    @test !(typeof(tuple(ones(N)...) .+ av) <: PatternVector)
    @test typeof(@. sin(av) * av + 1 + av) <: PatternVector
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: PatternVector
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: PatternVector
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    av2 = PatternVector(N, FillPattern(val))
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
    @test typeof((av2 .+ av).pattern) <: FinalValuePattern
    @test typeof((av33 .+ av).pattern) <: FinalValuePattern
    @test typeof((PatternVector(N, ZeroPattern(val)) .+ av).pattern) <: FinalValuePattern
    @test typeof((PatternVector(N, InitialValuePattern(val, val + 1)) .+ av).pattern) <: PaddedFillPattern
    @test typeof((PatternVector(N, EvenOddPattern(val, val + 1)) .+ av).pattern) <: PaddedEvenOddPattern

    pattern_eo = EvenOddPattern(0, 0)
    vec2 = PatternVector(N, pattern_eo)
    res = @. vec2 + av
    @test typeof(res.pattern) <: PaddedEvenOddPattern
    @test typeof((res .+ av).pattern) <: PaddedEvenOddPattern
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
end

@testset "PaddedFillPattern" begin
    @test_throws "length of PatternVector for pattern" PatternVector(2, PaddedFillPattern(0, 0, 0))
    @test length(PatternVector(3, PaddedFillPattern(0, 0, 0))) == 3
    N = 11
    val = 0.0
    av = PatternVector(N, PaddedFillPattern(val, val + 1, val + 2))
    av33 = PatternVector(N, PaddedFillPattern(0, 1, 2))
    @test av[1] == val
    @test av[2] == val + 1
    @test av[end] == val + 2
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    @show av
    av_c = collect(av)
    @test sum(av) ≈ sum(av_c)
    @test typeof(av[1:3]) <: PatternVector
    @test typeof(av[:]) <: PatternVector
    @test typeof(1 .+ av) <: PatternVector
    @test typeof(av .+ 1) <: PatternVector
    @test typeof(sin.(av)) <: PatternVector
    @test !(typeof(av .+ tuple(ones(N)...)) <: PatternVector)
    @test !(typeof(tuple(ones(N)...) .+ av) <: PatternVector)
    @test typeof(@. sin(av) * av + 1 + av) <: PatternVector
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: PatternVector
    @test typeof(@. sin(cos(av)) * av * av + exp(1) + exp(av)) <: PatternVector
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: PatternVector
    @test all(@. av ≈ av_c)
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    av2 = PatternVector(N, FillPattern(val))
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
    @test typeof((av2 .+ av).pattern) <: PaddedFillPattern
    @test typeof((av33 .+ av).pattern) <: PaddedFillPattern
    @test typeof((PatternVector(N, ZeroPattern(val)) .+ av).pattern) <: PaddedFillPattern
    @test typeof((PatternVector(N, InitialValuePattern(val, val + 1)) .+ av).pattern) <: PaddedFillPattern
    @test typeof((PatternVector(N, FinalValuePattern(val, val + 1)) .+ av).pattern) <: PaddedFillPattern
    @test typeof((PatternVector(N, EvenOddPattern(val, val + 1)) .+ av).pattern) <: PaddedEvenOddPattern

    pattern_eo = EvenOddPattern(0, 0)
    vec2 = PatternVector(N, pattern_eo)
    res = @. vec2 + av
    @test typeof(res.pattern) <: PaddedEvenOddPattern
    @test typeof((res .+ av).pattern) <: PaddedEvenOddPattern
    @test all(@. exp(av) + av + av2 ≈ exp(av_c) + av_c + av2)
end

@testset "PaddedEvenOddPattern" begin
    N = 11
    av = PatternVector(N, PaddedEvenOddPattern(-2.0, 3.0, 2.0, 4.0))
    @test_throws "length of PatternVector for pattern" PatternVector(3, PaddedEvenOddPattern(0.0, 0.0, 0.0, 0.0))
    @test length(PatternVector(4, PaddedEvenOddPattern(0.0, 0.0, 0.0, 0.0))) == 4
    @test_throws DomainError av[1:3]
    @test av[1] == -2.0
    @test av[2] == 3.0
    @test av[3] == 2.0
    @test av[4] == 3.0
    @test av[end] == 4.0
    @show av
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    av_c = collect(av)
    @test typeof(av[1:1:5]) <: AlternatePaddedVector_test
    @test typeof(av[:]) <: AlternatePaddedVector_test
    @test typeof(1 .+ av) <: AlternatePaddedVector_test
    @test typeof(av .+ 1) <: AlternatePaddedVector_test
    @test typeof(sin.(av)) <: AlternatePaddedVector_test
    @test typeof(@. sin(av) * av + 1 + av) <: AlternatePaddedVector_test
    @test typeof(@. sin(av) * av + 1 + exp(av)) <: AlternatePaddedVector_test
    @test typeof(@. sin(av) * av * av + 1 + exp(av)) <: AlternatePaddedVector_test
    @test typeof(@. 2 + sin(av) * av + 1 + exp(av)) <: AlternatePaddedVector_test
    @test typeof(@. 2 + sin(av) * av + 1 + log(abs(av))) <: AlternatePaddedVector_test
    @test typeof(@. 2 + sin(cos(av)) * av + 1 + exp(av) + exp(1)) <: AlternatePaddedVector_test
    @test !(typeof(av .+ tuple(ones(N)...)) <: AlternatePaddedVector_test)
    @test !(typeof(tuple(ones(N)...) .+ av) <: AlternateVector_test)
    @test all(@. av ≈ av_c)
    @test all(@. av[1:5] ≈ av_c[1:5])
    @test all(@. av[3:2:9] ≈ av_c[3:2:9])
    @test all(@. av[1:1:9] ≈ av_c[1:1:9])
    @test all(@. av[4:9] ≈ av_c[4:9])
    @test all(@. sin(av) ≈ sin(av_c))
    @test all(@. exp(av) + av ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av + 2 ≈ exp(av_c) + av_c + 2)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av)
    @test all(@. exp(av) + av_c ≈ exp(av_c) + av_c)
    @test all(@. exp(av) + av_c + av * av_c ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. (exp(av) * av_c) + (av * av_c) ≈ exp(av_c) * av_c + av * av_c)
    @test all(@. exp(av) + av + av * av ≈ exp(av_c) + av_c + av * av_c)
    @test all(@. exp(av + sin(1 + av)) + av + av * av ≈ exp(av_c + sin(1 + av_c)) + av_c + av * av_c)
    @test sum(av) ≈ sum(av_c)
    av_d = PatternVector(N, PaddedEvenOddPattern(Dates.Date(1992, 1, 1), Dates.Date(1992, 9, 1), Dates.Date(1922, 1, 1), Dates.Date(1392, 10, 1)))
    av_d_1 = collect(av_d)
    one_day = Dates.Day(1)
    res_av_with_ref = @. av_d + one_day
    @test all(@. res_av_with_ref == av_d_1 + one_day)
    #mixture
    av_1 = PatternVector(N, EvenOddPattern(-2.0, 3.0))
    @test typeof(av_1 .+ av) <: AlternatePaddedVector_test
    #test sparse
    sparse_p = spzeros(Float64, N)
    sparse_p[1] = 4.0
    @test typeof(sin.(av .* sparse_p)) <: typeof(sparse_p)

    #test lazy arrays
    D = LazyArray(@~ exp.(1:N))
    D_c = collect(D)
    res_mul_lazy_1 = D .* av
    res_mul_lazy_2 = av .* D
    res_mul = av_c .* D_c
    @test all(@. res_mul_lazy_1 ≈ res_mul)
    @test all(@. res_mul_lazy_2 ≈ res_mul)
    res_mul_lazy_1 = @. exp(av * av_c) + av * D * av * av_c + D * av
    res_mul_lazy_2 = @. exp(av_c * av_c) + av_c * D * av_c * av_c + D * av_c
    @test all(@. res_mul_lazy_1 ≈ res_mul_lazy_2)

    x_zero_dim = ZeroDimensionalVector(1)
    res_lazy_1_zero_dim = x_zero_dim .* av
    res_lazy_2_zero_dim = av .* x_zero_dim
    @test all(@. res_lazy_1_zero_dim ≈ res_lazy_2_zero_dim)
    res_lazy_1_zero_dim = @. (av_c * av) * x_zero_dim
    res_lazy_2_zero_dim = @. av_c * av * x_zero_dim
    @test all(@. res_lazy_1_zero_dim ≈ res_lazy_2_zero_dim)

    x_zero_dim_r = Array{Float64, 0}(undef)
    x_zero_dim_r .= 0
    res_zero_d_r = @. x_zero_dim_r * av
    res_zero_d = @. x_zero_dim_r * av_c
    @test all(@. res_zero_d ≈ res_zero_d_r)

    av_int = PatternVector(N, PaddedEvenOddPattern(-2, 3, 2, 4))
    @test all(@. exp(av) + av_int ≈ exp(av_c) + av_int)
    @test all(@. exp(av) + av_int ≈ av_int + exp(av))
end

@testset "Mixtures" begin
    N = 11
    av = PatternVector(N, PaddedEvenOddPattern(-2.0, 3.0, 2.0, 4.0))
    @test_throws DomainError av[1:3]
    @test av[1] == -2.0
    @test av[2] == 3.0
    @test av[3] == 2.0
    @test av[4] == 3.0
    @test av[end] == 4.0
    @show av
    Base.showarg(Core.CoreSTDOUT(), av, nothing)
    println(av)
    av_c = collect(av)
    #mixture
    av_1 = PatternVector(N, EvenOddPattern(-2.0, 3.0))
    pattern_zero = ZeroPattern(0.0)
    vec_zero = PatternVector(N, pattern_zero)
    @test typeof(av_1 .+ vec_zero) <: AlternateVector_test
    pattern_ones = FillPattern(1.0)
    vec_one = PatternVector(N, pattern_ones)
    @test typeof(vec_zero .+ vec_one) <: typeof(vec_one)
    @test typeof(vec_one .+ vec_zero) <: typeof(vec_one)
    @test typeof(av_1 .+ vec_one) <: AlternateVector_test
    @test typeof(av_1 .+ vec_zero) <: AlternateVector_test
    @test typeof(vec_zero .+ av_1) <: AlternateVector_test
    @test typeof(vec_one .+ av) <: AlternatePaddedVector_test
    @test typeof(vec_zero .+ av) <: AlternatePaddedVector_test
    @test typeof(vec_zero .+ av .+ vec_one .+ vec_zero .+ av_1) <: AlternatePaddedVector_test
    @test !(typeof(vec_zero .+ vec_one .+ vec_zero .+ av_1) <: AlternatePaddedVector_test)
    @test !(typeof(vec_zero .+ vec_one .+ vec_zero) <: AlternatePaddedVector_test)
    @test !(typeof(av_1 .+ vec_one) <: AlternatePaddedVector_test)
    @test !(typeof(av_1 .+ vec_zero) <: AlternatePaddedVector_test)

    @test typeof(av_1 .+ av) <: AlternatePaddedVector_test
    #test sparse
    sparse_p = spzeros(Float64, N)
    sparse_p[1] = 4.0
    @test typeof(sin.(av .* sparse_p)) <: typeof(sparse_p)

    #test lazy arrays
    D = LazyArray(@~ exp.(1:N))
    D_c = collect(D)
    res_mul_lazy_1 = D .* av
    res_mul_lazy_2 = av .* D
    res_mul = av_c .* D_c
    @test all(@. res_mul_lazy_1 ≈ res_mul)
    @test all(@. res_mul_lazy_2 ≈ res_mul)
    res_mul_lazy_1 = @. exp(av * av_c) + av * D * av * av_c + D * av
    res_mul_lazy_2 = @. exp(av_c * av_c) + av_c * D * av_c * av_c + D * av_c
    @test all(@. res_mul_lazy_1 ≈ res_mul_lazy_2)

    x_zero_dim = ZeroDimensionalVector(1)
    res_lazy_1_zero_dim = x_zero_dim .* av
    res_lazy_2_zero_dim = av .* x_zero_dim
    @test all(@. res_lazy_1_zero_dim ≈ res_lazy_2_zero_dim)
    res_lazy_1_zero_dim = @. (av_c * av) * x_zero_dim
    res_lazy_2_zero_dim = @. av_c * av * x_zero_dim
    @test all(@. res_lazy_1_zero_dim ≈ res_lazy_2_zero_dim)

    x_zero_dim_r = Array{Float64, 0}(undef)
    x_zero_dim_r .= 0
    res_zero_d_r = @. x_zero_dim_r * av
    res_zero_d = @. x_zero_dim_r * av_c
    @test all(@. res_zero_d ≈ res_zero_d_r)
end

@testset "SparseArraysExt for EvenOddPattern" begin
    N = 11
    pattern_iv = EvenOddPattern(-2.0, 3.0)
    av = PatternVector(N, pattern_iv)
    av_c = collect(av)
    #test sparse
    sparse_p = spzeros(Float64, N)
    sparse_p[1] = 4.0
    @test typeof(sin.(av .* sparse_p)) <: typeof(sparse_p)
    @test all(@. av * sparse_p ≈ av_c * sparse_p)
end

@testset "SparseArraysExt for PaddedEvenOddPattern" begin
    N = 11
    av = PatternVector(N, PaddedEvenOddPattern(-2.0, 3.0, 2.0, 4.0))
    av_c = collect(av)
    #test sparse
    sparse_p = spzeros(Float64, N)
    sparse_p[1] = 4.0
    @test typeof(sin.(av .* sparse_p)) <: typeof(sparse_p)
    @test all(@. av * sparse_p ≈ av_c * sparse_p)
end

@testset "Composite Broadcasting for EvenOddPattern" begin
    N = 11
    pattern_iv = EvenOddPattern(-2.0, 4.0)
    av = PatternVector(N, pattern_iv)
    global incr = 0
    function scalar_f_av(x)
        global incr += 1
        return sin(x)
    end
    res = @. scalar_f_av(av)
    @test incr == 2
    incr = 0
    av_c = collect(av)
    res = @. scalar_f_av(av) * av_c
    @test incr == 2
end

@testset "Composite Broadcasting for PaddedEvenOddPattern" begin
    N = 11
    pattern_iv = PaddedEvenOddPattern(-2.0, 3.0, 2.0, 4.0)
    av = PatternVector(N, pattern_iv)
    global incr = 0
    function scalar_f(x)
        global incr += 1
        return sin(x)
    end
    res = @. scalar_f(av)
    @test incr == 4
    incr = 0
    av_c = collect(av)
    res = @. scalar_f(av) * av_c
    @test incr == 4
end

# Nested broadcasts mixing PatternVectors and dense arrays must be inferable: an inference failure makes
# Enzyme drop gradients on Julia 1.11 (see test_Enzyme.jl), besides costing a dynamic dispatch.
@testset "Inference of nested mixed broadcasts" begin
    pv = PatternVector(11, FillPattern(1.5))
    pv2 = PatternVector(11, PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0))
    x = rand(11)
    X = rand(11, 3)
    f1(p, x) = cos.(p .* x) .+ p
    f2(p, q, x) = exp.(sin.(q .* x) .* p) .- q ./ x
    f3(p, q, X) = X .* (p .+ q) .+ sin.(p)
    # a literal power and a Rational one level deeper: a dynamic call per element on Julia 1.10 with its own
    # Broadcast.flatten (FinancialFFT.jl#137, #39)
    f4(p, x) = @. p * exp(x) / (1 // 4 + x^2)
    f5(p, q, x) = @. p * exp(cos(x * q + 1) - x^2 / (1 + x^2)) / (2 + sqrt(x))
    @test @inferred(f1(pv, x)) ≈ f1(collect(pv), x)
    @test @inferred(f2(pv, pv2, x)) ≈ f2(collect(pv), collect(pv2), x)
    @test @inferred(f3(pv, pv2, X)) ≈ f3(collect(pv), collect(pv2), X)
    @test @inferred(f4(pv, x)) ≈ f4(collect(pv), x)
    @test @inferred(f5(pv, pv2, x)) ≈ f5(collect(pv), collect(pv2), x)
end

@testset "Indexing with any AbstractRange (Base.OneTo, step ranges)" begin
    for p in (EvenOddPattern(1.0, 2.0), FillPattern(5.0), InitialValuePattern(1.0, 2.0), FinalValuePattern(1.0, 2.0), PaddedFillPattern(1.0, 2.0, 3.0), PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0))
        v = PatternVector(9, p)
        @test v[Base.OneTo(5)] isa PatternVector
        @test collect(v[Base.OneTo(5)]) == collect(v)[1:5]
        @test collect(v[2:2:8]) == collect(v)[2:2:8]
    end
end

# An array whose broadcast style is Broadcast.ArrayStyle{A}, an AbstractArrayStyle{Any} (the style of Reactant's arrays)
struct ArrayStyleVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(x::ArrayStyleVector) = size(x.data)
Base.getindex(x::ArrayStyleVector, i::Int) = x.data[i]
Base.setindex!(x::ArrayStyleVector, v, i::Int) = (x.data[i] = v)
Base.BroadcastStyle(::Type{<:ArrayStyleVector}) = Broadcast.ArrayStyle{ArrayStyleVector}()
Base.similar(bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{ArrayStyleVector}}, ::Type{T}) where {T} = ArrayStyleVector(similar(Vector{T}, axes(bc)))

@testset "Broadcast with an ArrayStyle{A} array" begin
    pv = PatternVector(6, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0))
    y = ArrayStyleVector(collect(1.0:6.0))
    @test pv .* y isa ArrayStyleVector
    @test pv .* y == collect(pv) .* collect(y)
    @test y .* pv == collect(y) .* collect(pv)
    @test exp.(pv) .+ 2 .* y ≈ exp.(collect(pv)) .+ 2 .* collect(y)
    # after a dense array: Base has no style for (dense, ArrayStyle) in this order, only for the opposite one
    x = collect(0.5:5.5)
    @test pv .* x .* y isa ArrayStyleVector
    @test pv .* x .* y == collect(pv) .* x .* collect(y)
end

include("test_Zygote.jl")
include("test_Mooncake.jl")
include("test_ReverseDiff.jl")
include("test_Enzyme.jl")

# A number that counts the rationals built from it
const rational_calls = Ref(0)
struct CountedNumerator <: Number
    num::Int
end
Base.://(x::CountedNumerator, den::Integer) = (rational_calls[] += 1; x.num // den)

@testset "Nested mixed broadcasts" begin
    n = 2^12
    s = PatternVector(n, EvenOddPattern(Int8(1), Int8(-1)))
    s_dense = collect(s)
    x = collect(range(0.5, 1.5, length = n))
    y = complex.(x, reverse(x))
    a = 0.25

    nested_real(s, y, a) = @. a * real(s * y)
    nested_sum(s, y) = @. s * y + y
    scalar_left(s, y) = @. 3.0 / (2 * pi) * s * real(y)
    scalar_right(s, y) = @. 3.0 / (2 * pi) * real(y) * s
    scalar_nested(s, y) = @. 3.0 / (2 * pi) * real(s * y)
    function allocated_after_compilation(f, args...)
        f(args...)
        return @allocated f(args...)
    end

    @testset "same result and same memory as a dense vector" begin
        for (f, args) in ((nested_real, (y, a)), (nested_sum, (y,)), (scalar_left, (y,)), (scalar_right, (y,)), (scalar_nested, (y,)))
            res = f(s, args...)
            @test res isa Vector
            @test res ≈ f(s_dense, args...)
            @test allocated_after_compilation(f, s, args...) <= 2 * allocated_after_compilation(f, s_dense, args...)
        end
    end

    @testset "pure pattern parts are evaluated on the pattern" begin
        calls = Ref(0)
        counted(v) = (calls[] += 1; 2 * v)
        res = @. counted(s) * x
        @test calls[] == 2
        @test res ≈ 2 .* s_dense .* x
        calls[] = 0
        res = @. a * real(counted(s) * y) + x
        @test calls[] == 2
        @test res ≈ @. a * real(2 * s_dense * y) + x
        calls[] = 0
        res = @. counted(s) + counted(s)
        @test res isa PatternVector
        @test calls[] == 4
    end

    @testset "only arithmetic on scalars is evaluated once" begin
        # As in Base, anything else stays element by element: it can be impure.
        res = @. rand() * x * s
        @test length(unique(res ./ (x .* s_dense))) > 1
        res = @. x * s * rand()
        @test length(unique(res ./ (x .* s_dense))) > 1
        calls = Ref(0)
        counted() = (calls[] += 1; 2.0)
        res = @. (2 * counted()) * x * s
        @test calls[] == n
        @test res ≈ 4 .* x .* s_dense
        # A Rational literal is arithmetic too (#31): built once, not once per element (CountedNumerator counts its //).
        rational_calls[] = 0
        one_counted = CountedNumerator(1)
        @test (@. s * x / (one_counted // 4 + x^2)) == @. s_dense * x / (0.25 + x^2)
        @test rational_calls[] == 1
        rational(s, x) = @. s * x / (1 // 4 + x^2)
        @test rational(s, x) isa Vector
        @test rational(s, x) == @. s_dense * x / (0.25 + x^2)
    end
end

@testset "dot" begin
    using LinearAlgebra
    n = 7
    y = randn(n)
    yc = randn(ComplexF64, n)
    for p in (PatternVector(n, FillPattern(2.5)), PatternVector(n, EvenOddPattern(-1.0, 3.0)), PatternVector(n, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0)), PatternVector(n, FillPattern(1.0 + 2.0im)))
        p_dense = collect(p)
        @test dot(p, y) ≈ dot(p_dense, y)
        @test dot(y, p) ≈ dot(y, p_dense)
        @test dot(p, yc) ≈ dot(p_dense, yc)
        @test dot(yc, p) ≈ dot(yc, p_dense)
        for q in (PatternVector(n, FillPattern(-0.5)), PatternVector(n, EvenOddPattern(2.0, 1.0)))
            @test dot(p, q) ≈ dot(p_dense, collect(q))
            @test dot(q, p) ≈ dot(collect(q), p_dense)
        end
        @test_throws DimensionMismatch dot(p, randn(n + 1))
        @test_throws DimensionMismatch dot(randn(n + 1), p)
    end
    # the lazy reduction with a dense array: every pattern, both parities, any array the broadcast accepts
    for m in (8, 9), p in (PatternVector(m, EvenOddPattern(-1.0, 3.0)), PatternVector(m, InitialValuePattern(0.5, 2.0)), PatternVector(m, FinalValuePattern(2.0, 0.5)), PatternVector(m, PaddedFillPattern(0.5, 1.0, 0.5)), PatternVector(m, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0)), PatternVector(m, ZeroPattern(0.0)), PatternVector(m, EvenOddPattern(1.0 + 2.0im, -1.0im)), PatternVector(m, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1))), PatternVector(m, EvenOddPattern(1.0f0, 2.0f0)))
        p_dense = collect(p)
        Y = randn(m, 2)
        for v in (randn(m), randn(ComplexF64, m), randn(Float32, m), rand(-3:3, m), 1:m, view(Y, :, 2))
            @test dot(p, v) ≈ dot(p_dense, v)
            @test dot(v, p) ≈ dot(v, p_dense)
        end
    end
    # no array of the products: the reduction allocates nothing proportional to the length
    p_big, y_big = PatternVector(10^5 + 1, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0)), randn(10^5 + 1)
    dot(p_big, y_big)
    @test (@allocated dot(p_big, y_big)) < 1000
    # sparse vectors and their views: SparseArrays' sum over the stored entries (#25)
    for m in (8, 9), p in (PatternVector(m, EvenOddPattern(-1.0, 3.0)), PatternVector(m, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0)), PatternVector(m, EvenOddPattern(1.0 + 2.0im, -1.0im)), PatternVector(m, ZeroPattern(0.0)))
        p_dense = collect(p)
        S = sprand(m, 3, 0.5)
        for v in (sprand(m, 0.5), sprand(ComplexF64, m, 0.5), spzeros(m), view(S, :, 2), view(sprand(m + 2, 0.5), 2:(m+1)))
            @test dot(p, v) ≈ dot(p_dense, collect(v))
            @test dot(v, p) ≈ dot(collect(v), p_dense)
        end
        @test_throws DimensionMismatch dot(p, sprand(m + 1, 0.5))
        @test_throws DimensionMismatch dot(sprand(m + 1, 0.5), p)
    end
    # ambiguities among the methods of this package (those with the methods of other packages depend on what is loaded)
    own(m) = parentmodule(m) === PatternVectors || startswith(string(parentmodule(m)), "ReverseDiffExt")
    @test isempty(filter(pair -> any(m -> m.name == :dot, pair) && all(own, pair), detect_ambiguities(PatternVectors)))
    # only the stored entries of a sparse vector are read (#25): a reduction over every index would meet Inf * 0.0, a NaN
    p_inf, v_odd = PatternVector(6, EvenOddPattern(1.0, Inf)), sparsevec([1, 3], [2.0, 3.0], 6)
    @test dot(p_inf, v_odd) == dot(v_odd, p_inf) == 5.0
end
