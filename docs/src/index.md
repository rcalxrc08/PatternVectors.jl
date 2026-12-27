```@raw html
<div class="fc-hero">
<div class="fc-hero-text">
<p class="fc-eyebrow"><img src="assets/logo.png" alt="" width="28" height="28"> PatternVectors.jl</p>
```

# Structured Vectors, Stored as Patterns

```@raw html
<p class="fc-lede">An immutable AbstractVector that stores a few values and the rule for where they go: O(1) memory, broadcasts evaluated once per distinct value, isbits for GPU kernels, and gradients on the pattern values with Zygote, Mooncake and Enzyme.</p>
<nav class="fc-cta">
<a class="fc-btn fc-btn-primary" href="#Quick-start">Get Started <span aria-hidden="true">→</span></a>
<a class="fc-btn" href="https://github.com/rcalxrc08/PatternVectors.jl"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg> View on GitHub</a>
</nav>
<pre class="fc-hero-code"><code><span class="k">w</span> = PatternVector(n, PaddedEvenOddPattern(1.0, 4.0, 2.0, 1.0))  <span class="c"># Simpson</span>
<span class="k">I</span> = h / 3 * sum(w .* f.(x))      <span class="c"># one fused loop, CPU or GPU</span>
<span class="k">e</span> = exp.(w)                      <span class="c"># exp evaluated 4 times</span></code></pre>
</div>
<figure class="fc-hero-figure">
<img src="assets/figures/hero-patterns-dark.svg" alt="The patterns of PatternVectors.jl, each a vector of 20 elements coloured by value">
<img src="assets/figures/hero-patterns-light.svg" alt="The patterns of PatternVectors.jl, each a vector of 20 elements coloured by value">
<figcaption><span class="fc-legend"><i class="fc-ramp"></i>element value</span>
Read from PatternVectors when this site was built: 20 elements each, and how many values each stores.</figcaption>
</figure>
</div>
```


```@example home
Main.DocumentationFigures.hero_stats()  # hide
```

## Quick start

```@raw html
<p class="fc-section-lede">Every output is computed when this site is built.</p>
```

```@raw html
<div class="fc-step"><span class="fc-step-n">1</span><div><h3>Install the package</h3><p>From LocalRegistry, added once.</p></div></div>
```

```julia
using Pkg
Pkg.Registry.add(Pkg.RegistrySpec(url = "https://github.com/rcalxrc08/LocalRegistry.git"))
Pkg.add("PatternVectors")
```

```@raw html
<div class="fc-step"><span class="fc-step-n">2</span><div><h3>Build two vectors</h3><p>A length and a pattern.</p></div></div>
```

```@example quickstart
using PatternVectors
x = PatternVector(10, EvenOddPattern(0.2, 2.3))
z = PatternVector(10, PaddedEvenOddPattern(0.2, -2.0, 4.0, 2.3))
```

```@raw html
<div class="fc-step"><span class="fc-step-n">3</span><div><h3>Broadcast on patterns</h3><p>sin is evaluated twice, and the result is still a PatternVector.</p></div></div>
```

```@example quickstart
@. sin(x) + exp(z)
```

```@raw html
<div class="fc-step"><span class="fc-step-n">4</span><div><h3>Mix with a dense vector</h3><p>A Vector, in one fused loop.</p></div></div>
```

```@example quickstart
y = randn(10)
@. sin(x) * y + z
```

```@raw html
<div class="fc-step"><span class="fc-step-n">5</span><div><h3>Index and sum</h3><p>Ranges keep the pattern; sum is O(1).</p></div></div>
```

```@example quickstart
z[2:2:8], sum(z)
```

## The mathematics in short

A pattern gives each index a class ``c(i)``, and each of the ``k`` classes a value ``\theta_j``. The vector is a linear map of its values,

```math
v = P\, \theta , \qquad v_i = \theta_{c(i)} ,
```

with ``P`` a matrix of zeros and ones that is never formed. Everything the package does follows from three identities, with ``m_j`` the number of elements of the class ``j``:

```math
f.(P\, \theta) = P\, f.(\theta) , \qquad \sum_i v_i = \sum_{j=1}^{k} m_j\, \theta_j , \qquad \bar\theta = P^\top \bar v .
```

A broadcast evaluates the function ``k`` times, a sum costs ``k`` operations, and the gradient with respect to the vector is a sum over each class, without a dense vector in between. [Patterns as linear maps](theory.md) has the proofs, the case of two
patterns, and the weights of the quadrature rules with their errors.

## Results

```@raw html
<p class="fc-section-lede">Measured with <code>benchmark/docs_tables.jl</code> on an Intel i7-8550U, one thread, n = 10⁵; the numbers are in <a href="performance/">Performance</a>.</p>
<div class="fc-tabs">
<input type="radio" name="fc-results" id="fc-results-1" checked><label for="fc-results-1">Gradients</label>
<div class="fc-tab-panels">
<figure class="fc-tab-panel"><img src="assets/figures/gradients-dark.svg" alt="Gradient time with a dense vector and with a PatternVector, per AD backend"><img src="assets/figures/gradients-light.svg" alt="Gradient time with a dense vector and with a PatternVector, per AD backend"><figcaption><b>Gradients.</b> The same weights as a dense vector or as a PatternVector, per backend, log scale. The last case involves only the PatternVector: its cost does not depend on n.</figcaption></figure>
</div>
</div>
```

## What it does

- **Seven patterns**: [`ZeroPattern`](@ref), [`FillPattern`](@ref), [`InitialValuePattern`](@ref), [`FinalValuePattern`](@ref), [`PaddedFillPattern`](@ref), [`EvenOddPattern`](@ref), [`PaddedEvenOddPattern`](@ref). They cover the weights of the
  quadrature rules, alternating signs and boundary values.
- **Broadcasts on patterns** evaluate the function once per distinct value and return a `PatternVector`.
- **Fused with dense arrays**: mixed with an `Array` or a `CuArray`, the result has the type of the dense array, computed in one pass without temporary arrays.
- **`isbits`**: a `PatternVector` holds its length and its values, so it enters a GPU kernel as it is.
- **`sum`, `dot` and ranges** without iterating over the elements.
- **Differentiable** with Zygote, Mooncake, Enzyme and ReverseDiff, with gradients accumulated on the pattern values.
- **Any number type**: `Float16`, `Float64`, irrationals, dual numbers.
- **Extensible**: a new pattern is a handful of methods ([New patterns](usage.md#New-patterns)).

## How it fits together

```@raw html
<p class="fc-section-lede">A broadcast on patterns stays a pattern; mixed with a dense array it fuses into one loop; reverse mode accumulates the gradient on the few stored values.</p>
<div class="fc-arch">
<ol class="fc-flow" style="--fc-steps: 6">
<li><span class="fc-node-k">01</span><b>Pattern values</b><span>a few scalars</span></li>
<li class="fc-core"><span class="fc-node-k">02</span><b>PatternVector</b><span><code>PatternVector(n, pattern)</code></span></li>
<li><span class="fc-node-k">03</span><b>Pattern broadcast</b><span>once per distinct value</span></li>
<li><span class="fc-node-k">04</span><b>Mixed broadcast</b><span>with <code>Array</code> or <code>CuArray</code>, fused</span></li>
<li><span class="fc-node-k">05</span><b>Reduction</b><span><code>sum</code>, <code>dot</code>, in O(1) or one pass</span></li>
<li class="fc-out"><span class="fc-node-k">06</span><b>Gradient</b><span>on the pattern values</span></li>
</ol>
</div>
```

## Similar packages

- [FillArrays.jl](https://github.com/JuliaArrays/FillArrays.jl): lazy constant arrays (`Fill`, `Zeros`, `Ones`) of any
  dimension, the multidimensional counterpart of `FillPattern` and `ZeroPattern`; broadcasts of functions of three
  arguments (`muladd`, `ifelse`) materialize them, where a `PatternVector` stays one (see [Automatic differentiation](ad.md)).
- [LazyArrays.jl](https://github.com/JuliaArrays/LazyArrays.jl): lazy concatenations and broadcasts; a padded vector
  can be written as `Vcat(x, Fill(a, n - 2), y)`, though broadcasts over it are not reduced to the distinct values and
  alternating layouts are not covered.
- [SparseArrays](https://github.com/JuliaSparse/SparseArrays.jl): vectors that are zero except at a few indices.
- [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl): `isbits` arrays of small, fixed size, for the
  opposite case (few elements, all different).

PatternVectors.jl targets structured vectors of arbitrary length, with broadcasting, GPU and AD support built in.

## The ecosystem

A `PatternVector` mixes with GPU arrays without any specialization of the code and without scalar indexing:

```julia
using PatternVectors, CUDA
CUDA.allowscalar(false)
x = PatternVector(10, EvenOddPattern(0.2f0, 2.3f0))
y = cu(randn(Float32, 10))
@. sin(x) * y   # CuArray
```

[FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) and
[VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) depend on it. More
projects at [rcalxrc08.github.io](https://rcalxrc08.github.io/).

```@raw html
<div class="fc-next">
<a href="usage/"><b>Getting started</b><span>Building, indexing, broadcasting, Simpson's rule.</span></a>
<a href="ad/"><b>Automatic differentiation</b><span>Zygote, Mooncake, Enzyme, ReverseDiff.</span></a>
<a href="theory/"><b>Patterns as linear maps</b><span>Why it is fast, with the proofs.</span></a>
<a href="api/"><b>API reference</b><span>Every exported name.</span></a>
</div>
```
