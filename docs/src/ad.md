# Differentiate through a pattern

A pattern has a few values, so a derivative in it has a few numbers. Enzyme and Mooncake compute only those. Zygote does the same when the formula has patterns only.

- **With patterns only, or for a gradient that runs rarely**: Zygote is the least code
- **With long arrays too, for the shortest time**: Enzyme or Mooncake, see [What you gain](performance.md#In-a-gradient)
- **On a GPU**: Zygote or Mooncake
- **With ReverseDiff**: a pattern can be a constant next to tracked values, and has no derivative of its own

Usually you differentiate in the values, and build the pattern inside the function.

## Zygote

```@example ad
using PatternVectors, Zygote
x = [0.3, -1.2, 0.7, 2.1]
weighted(a, b) = sum(PatternVector(4, EvenOddPattern(a, b)) .* x)
Zygote.gradient(weighted, 0.3, 0.5)
```

The gradient in the vector itself is a pattern when the formula has only patterns:

```@example ad
v = PatternVector(10^12, PaddedEvenOddPattern(1.0, 2.0, 3.0, 4.0))
Zygote.gradient(v -> sum(v .* v), v)[1]
```

### Sums of your own arrays get cheaper too

Loading this package changes how Zygote differentiates `sum`, for every vector. The derivative of a sum is the same number for each element, and it is now a pattern and not a full array:

```@example ad
Zygote.gradient(x -> 2 * sum(x), x)[1]
```

For a million elements `sum(x)` needs less than a kilobyte in place of 7.6 MB.

## Mooncake

```julia
using Mooncake
cache = Mooncake.prepare_gradient_cache(weighted, 0.3, 0.5)
value, (_, da, db) = Mooncake.value_and_gradient!!(cache, weighted, 0.3, 0.5)
```

## Enzyme

```julia
using Enzyme
Enzyme.autodiff(Enzyme.Reverse, Const(weighted), Active, Active(0.3), Active(0.5))[1]
```

To differentiate in a `PatternVector`, pass it as `Active`, and not as `Duplicated`, whose result stays zero. The gradient is in the field `pattern` of the result. If you get an error on runtime activity, use `Enzyme.set_runtime_activity(Enzyme.Reverse)`.

## Two gradients in a vector

If you differentiate in the `PatternVector` itself, the packages answer two different questions:

- **Zygote** gives the derivative in each element, as for any vector
- **Enzyme and Mooncake** give the derivative in each stored value, which is the sum over the elements with that value

Take `sum(v .* v)` with the values 1, 2, 3, 4 above and a million elements. Zygote has `4.0` at the even places, and Enzyme has about `2.0e6`, which is half a million times `4.0`. Both are right. The derivatives in the numbers that you gave, such as `a` and `b` above, are the same with every package.

[Patterns as linear maps](theory.md#Gradients) has the formula of the gradient and its proof.
