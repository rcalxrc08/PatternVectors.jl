# Formulas of the documentation, generated with Symbolics at build time: the weights of the closed Newton–Cotes rules
# and their errors are derived, not typed, and the build checks that the composite weights are the patterns the pages
# use. Each function returns Markdown with display math, for an @eval block of the pages. The same approach as the
# formulas of VibratoMonteCarlo.jl and FinancialFFT.jl (docs/formulas.jl there).
using Symbolics, Latexify, Markdown, PatternVectors

display_math(lines) = Markdown.parse(join(("```math\n$l\n```" for l in lines), "\n\n"))
latex_rational(q) = (q < 0 ? "-" : "") * (denominator(q) == 1 ? string(abs(numerator(q))) : "\\frac{$(abs(numerator(q)))}{$(denominator(q))}")

const rules = ((name = "trapezoid", n = 1), (name = "Simpson", n = 2))

# The closed Newton–Cotes rule on the n + 1 nodes 0, h, ..., nh: the weights that integrate exactly every polynomial of
# degree n, from the moment equations sum_j w_j j^k = n^(k+1) / (k + 1), k = 0, ..., n, solved in exact rationals.
function newton_cotes(n)
    A = [Rational{BigInt}(j)^k for k = 0:n, j = 0:n]
    b = [Rational{BigInt}(n)^(k + 1) / (k + 1) for k = 0:n]
    return A \ b
end
function newton_cotes_weights()
    lines = map(rules) do rule
        w = newton_cotes(rule.n)
        terms = join(("$(latex_rational(c)) f_{$j}" for (j, c) in zip(0:rule.n, w)), " + ")
        "\\int_0^{$(rule.n == 1 ? "" : rule.n) h} f(x)\\, dx \\approx h \\left( $terms \\right) \\qquad \\text{($(rule.name))}"
    end
    return display_math(lines)
end

# The error of one panel, ∫ f - h Σ w_j f_j, for the Taylor polynomial of f around the middle m of the panel, with the
# derivatives f^(k)(m) as symbols: a series in h whose first term is the error of the rule.
@variables h
function panel_error(w, order)
    n = length(w) - 1
    fs = Symbolics.variables(:f, 0:order)
    f(x) = sum(fs[k+1] * x^k / factorial(k) for k = 0:order)
    half = n * h / 2
    exact = sum(fs[k+1] * (half^(k + 1) - (-half)^(k + 1)) / factorial(k + 1) for k = 0:order)
    quad = h * sum(Rational{Int}(w[j+1]) * f(j * h - half) for j = 0:n)
    return expand(exact - quad)
end
# Latexify writes f₄ as \mathtt{f{_4}}: the k-th derivative at the middle of the panel.
latex_error(e) = replace(latexify(e, env = :raw, mult_symbol = ""), r"\\mathtt\{f\{_(\d+)\}\}" => s"f^{(\1)}(m)")
function panel_errors()
    lines = map(rules) do rule
        "E_{\\text{$(rule.name)}} = " * latex_error(panel_error(newton_cotes(rule.n), 6)) * " + O(h^{8})"
    end
    return display_math(lines)
end

# The composite rule on N + 1 nodes: the panels side by side, the shared nodes counted twice. The result must be the
# pattern of the pages: PaddedFillPattern(1/2, 1, 1/2) and PaddedEvenOddPattern(1/3, 4/3, 2/3, 1/3).
function composite(w, N)
    n = length(w) - 1
    c = zeros(Rational{BigInt}, N + 1)
    for start = 0:n:(N-n)
        c[(start+1):(start+n+1)] .+= w
    end
    return c
end
const patterns = (trapezoid = PaddedFillPattern(1 / 2, 1.0, 1 / 2), Simpson = PaddedEvenOddPattern(1 / 3, 4 / 3, 2 / 3, 1 / 3))
function composite_weights()
    lines = map(rules) do rule
        N = 12
        c = composite(newton_cotes(rule.n), N)
        @assert Float64.(c) ≈ collect(PatternVector(N + 1, patterns[Symbol(rule.name)])) "composite $(rule.name) weights"
        shown = join(latex_rational.(c[1:5]), ", ") * ", \\ldots, " * join(latex_rational.(c[(end-2):end]), ", ")
        "w_{\\text{$(rule.name)}} = \\left( $shown \\right)"
    end
    return display_math(lines)
end
# The error of the composite rule on [a, b]: (b - a) / (n h) panels, each with the leading error of its rule.
function composite_errors()
    lines = map(rules) do rule
        e = panel_error(newton_cotes(rule.n), 6)
        p = rule.n == 1 ? 3 : 5     # the order of the leading term, read below from the series
        coefficient = Symbolics.coeff(e, h^p)
        @assert !isequal(coefficient, 0) && all(isequal(Symbolics.coeff(e, h^k), 0) for k = 1:(p-1)) "leading term of $(rule.name)"
        c = Symbolics.value(Symbolics.coeff(coefficient, Symbolics.variables(:f, 0:6)[p]))
        q = Rational{Int}(c) // rule.n
        "\\int_a^b f(x)\\, dx - Q_{\\text{$(rule.name)}} = $(latex_rational(q)) (b - a)\\, h^{$(p - 1)} f^{($(p - 1))}(\\xi)"
    end
    return display_math(lines)
end
