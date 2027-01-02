# The benchmark suite, `SUITE[operation][case]`, which AirspeedVelocity.jl compares with main on every pull request (Benchmark.yml).
# A row for each path of the package, and the patterns as the packages that use them have them: weights of a quadrature, in Int8 next to an
# array of floats, of complex numbers or of dual numbers. How a row is chosen: benchmark/CONTEXT.md.
using PatternVectors, BenchmarkTools, Zygote, Mooncake, ReverseDiff, ForwardDiff, LinearAlgebra
# a fifth of a second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.2

const N = 10_000
const PATTERNS = ("ZeroPattern" => v -> ZeroPattern(v[1]), "FillPattern" => v -> FillPattern(v[1]), "InitialValuePattern" => v -> InitialValuePattern(v[1], v[2]), "FinalValuePattern" => v -> FinalValuePattern(v[1], v[2]), "PaddedFillPattern" => v -> PaddedFillPattern(v[1], v[2], v[3]), "EvenOddPattern" => v -> EvenOddPattern(v[1], v[2]), "PaddedEvenOddPattern" => v -> PaddedEvenOddPattern(v[1], v[2], v[3], v[4]))
const VALUES, WEIGHTS = (0.3, 1.2, 0.7, 0.4), Int8.((1, 4, 2, 1))
patterned(pattern, values) = PatternVector(N, pattern(values))
const SIMPSON, TRAPEZOID = last(PATTERNS[7]), last(PATTERNS[5])

const x = collect(range(0.1, 2.0; length = N))
const ARRAYS = ("Float64" => x, "Float32" => Float32.(x), "ComplexF64" => complex.(x, 1.0), "Dual" => ForwardDiff.Dual.(x, 1.0))

const SUITE = BenchmarkGroup()

# The pattern alone: a few values are computed, whatever the length. Nanoseconds, so a change of some nanoseconds is noise; the row is there
# to see a computation that starts to grow with the length. Behind a Ref, or the compiler computes the sum itself
for (name, pattern) in PATTERNS
    p = patterned(pattern, VALUES)
    SUITE["sum(exp.(p))"][name] = @benchmarkable sum(exp.($(Ref(p))[]))
end

# The pattern in a broadcast with an array: a loop for each pattern, then the types of the array on the weights of Simpson's rule
product(p, x) = @. p * (x * x + 1)
for (name, pattern) in PATTERNS
    SUITE["p .* f.(x)"]["$name, Float64"] = @benchmarkable product($(patterned(pattern, VALUES)), $x)
    SUITE["dot(p, x)"]["$name, Float64"] = @benchmarkable dot($(patterned(pattern, VALUES)), $x)
end
for (type, y) in ARRAYS
    p = patterned(SIMPSON, WEIGHTS)
    SUITE["p .* f.(x)"]["Int8 weights, $type"] = @benchmarkable product($p, $y)
    SUITE["dot(p, x)"]["Int8 weights, $type"] = @benchmarkable dot($p, $y)
    # a quadrature: the sum of the terms without their array
    SUITE["dot(p, f.(x)), lazy"]["Int8 weights, $type"] = @benchmarkable dot($p, Broadcast.instantiate(Broadcast.broadcasted(abs2, $y)))
end
# two patterns of a different kind, and a few more arguments
mixed(p, q, x, y) = @. p * q * x + y
SUITE["p .* q .* x .+ y"]["Padded fill and even-odd, Float64"] = @benchmarkable mixed($(patterned(TRAPEZOID, WEIGHTS)), $(patterned(SIMPSON, VALUES)), $x, $x)
# the same loops on an array of the same values: the control, whose ratio has to be 1
SUITE["p .* f.(x)"]["array, control"] = @benchmarkable product($(collect(patterned(SIMPSON, VALUES))), $x)
SUITE["dot(p, x)"]["array, control"] = @benchmarkable dot($(collect(patterned(SIMPSON, VALUES))), $x)

# Gradients of a quadrature in the array and in the values of the pattern, with every back-end that has a rule of the package
quadrature(p, x) = sum(@. p * exp(-x))
by_dot(p, x) = dot(p, exp.(-1 .* x))
of_pattern(p, x) = sum(exp.(p) .* p)
for (name, f) in ("sum(p .* f.(x))" => quadrature, "dot(p, f.(x))" => by_dot, "sum(exp.(p) .* p)" => of_pattern), (weights, p) in ("values" => patterned(SIMPSON, VALUES), "Int8 weights" => patterned(SIMPSON, WEIGHTS))
    f === of_pattern && weights == "Int8 weights" && continue
    SUITE["gradient"][name]["$weights, Zygote"] = @benchmarkable Zygote.gradient($f, $p, $x)
    rule = Mooncake.build_rrule(f, p, x)
    SUITE["gradient"][name]["$weights, Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($rule, $f, $p, $x)
    f === of_pattern || (SUITE["gradient"][name]["$weights, ReverseDiff"] = @benchmarkable ReverseDiff.gradient(y -> $f($p, y), $x))
end
