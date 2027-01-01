# What you gain

A pattern saves memory always, and time in two cases: when a function of the weights is expensive, and in a gradient.

## In a gradient

The chart has the time of a gradient in the four values of the weights and in the vector `x`, with the weights as a normal vector and as a pattern. There are 100,000 elements:

![Time of two gradients with four packages, with a normal vector and with a pattern](assets/figures/gradients-light.svg)![Time of two gradients with four packages, with a normal vector and with a pattern](assets/figures/gradients-dark.svg)

```@example performance
Main.DocumentationFigures.measured_note()  # hide
```

When the formula has only patterns, the length does not count: the gradient of `sum(exp.(w) .* w)` took milliseconds with a normal vector, and less than 3 μs with a pattern.

## In a sum

Here the weights alternate between 1 and −1. A loop, a full vector of weights and a pattern give the same sum:

```@example performance
using PatternVectors, BenchmarkTools

function with_loop(y)
    total = zero(eltype(y))
    for i in eachindex(y)
        total += ifelse(isodd(i), y[i], -y[i])
    end
    return total
end
function with_vector(y)
    weights = [ifelse(isodd(i), 1.0, -1.0) for i in eachindex(y)]
    return sum(weights .* y)
end
with_pattern(y) = sum(PatternVector(length(y), EvenOddPattern(1.0, -1.0)) .* y)

y = randn(10_000)
with_loop(y) ≈ with_vector(y) ≈ with_pattern(y)
```

![Time of the three sums of 10,000 elements](assets/figures/sums-light.svg)![Time of the three sums of 10,000 elements](assets/figures/sums-dark.svg)

```@example performance
Main.DocumentationFigures.timed_note()  # hide
```

The loop is short here, but it does not run on a GPU and it is slower in a gradient. The pattern is one line, and works in both.
