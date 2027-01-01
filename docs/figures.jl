# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader.
using BenchmarkTools, PatternVectors, Plots, Printf, TOML
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))

# The palette of the figures, in the order of its use: blue, teal, amber; `quiet` for the marks that are context. The diverging
# pair is blue below zero and amber above. The light variants are darker steps of the same hues.
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b"], quiet = "#a7adb8", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec", mesh = ["#dfe5f0", "#8fa9d6"], diverging = ["#2563d9", "#f1efeb", "#c47a12"], ramp = ["#9db8ec", "#2563d9", "#12306b"]), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d"], quiet = "#5a6684", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e", mesh = ["#1b2442", "#3d5596"], diverging = ["#4f8cff", "#1d2540", "#ffb84d"], ramp = ["#c3d6ff", "#4f8cff", "#2b4a8c"]))
# The second encoding of the series, for a reader who does not see the colours
const MARKERS = [:circle, :rect, :utriangle]

# 760 points wide, the column of the text: on a phone a figure scrolls inside its frame instead of getting too small to read (site.css)
function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 10, titlelocation = :left, left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The @example blocks of a page, run in a module of their own up to the one that defines `last_name`, so that a figure
# shows the data of the page without a copy of its code. The bindings are newer than this function: they are read in
# the latest world.
function page_module(page_name, block_name, last_name)
    page = read(joinpath(@__DIR__, "src", page_name), String)
    # not the name of the block alone: a page may give it to a variable, and a module has its own name as a constant
    example = Module(Symbol(block_name, :_page))
    for block in eachmatch(Regex("```@example $block_name\\r?\\n(.*?)```", "s"), page)
        Base.include_string(example, block.captures[1])
        Base.invokelatest(isdefined, example, last_name) && break
    end
    return example
end
"The variables `names` of a page, as a named tuple."
from_page(page, names...) = Base.invokelatest(() -> NamedTuple{names}(map(name -> getfield(page, name), names)))

# The picture of the home page, an SVG written by hand: the weights of the @example block of index.md, and the values they store
function hero_svg(theme, w)
    W, H, left, right, base, unit = 960, 720, 40, 920, 430, 270
    values = [getfield(w.pattern, k) for k = 1:fieldcount(typeof(w.pattern))]
    n = length(w)
    # the place in memory of each element: the ends, and the two parities between them
    class(i) = i == 1 ? 1 : i == n ? 4 : iseven(i) ? 2 : 3
    all(i -> w[i] == values[class(i)], 1:n) || error("the picture of the home page does not show the vector")
    colours = (theme.quiet, theme.series[1], theme.series[3], theme.series[2])
    step = (right - left) / n
    label(x, y, s; size = 21, colour = theme.muted, anchor = "middle") = @sprintf("<text x=\"%.1f\" y=\"%.1f\" fill=\"%s\" font-size=\"%d\" text-anchor=\"%s\">%s</text>", x, y, colour, size, anchor, s)
    thirds(v) = "$(round(Int, 3v))/3"
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">""")
    print(io, label(left, 36, "the vector: $n elements"; anchor = "start", colour = theme.text))
    for i = 1:n
        x, h = left + (i - 1) * step, unit * w[i]
        print(io, @sprintf("<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" rx=\"4\" fill=\"%s\"/>", x + 4, base - h, step - 8, h, colours[class(i)]))
        (i == 1 || i == n || i % 5 == 0) && print(io, label(x + step / 2, base + 30, string(i); size = 19))
    end
    print(io, label(left, 540, "in memory: the length and $(length(values)) values"; anchor = "start", colour = theme.text))
    width, gap = 150, 24
    for (k, v) in enumerate(values)
        x = left + (k - 1) * (width + gap)
        print(io, "<rect x=\"$x\" y=\"566\" width=\"$width\" height=\"70\" rx=\"8\" fill=\"$(colours[k])\"/>", label(x + width / 2, 610, thirds(v); size = 26, colour = theme.ring))
        print(io, label(x + width / 2, 668, ("first", "even places", "odd places", "last")[k]; size = 20))
    end
    print(io, "</svg>")
    return String(take!(io))
end
let page = from_page(page_module("index.md", "home", :integral), :w)
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-$name.svg"), hero_svg(theme, page.w))
    end
end

# ---------- Times ----------

const MEASURED = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "measurements.toml"))
note(text) = HTML("<p class=\"fc-machine\">$text</p>")
measured_note() = note("Measured in $(MEASURED["measured"]) with $(MEASURED["versions"]) on a laptop ($(MEASURED["cpu"])).")
timed_note() = note("Shortest time of each, measured when this site was built, on one thread ($(strip(Sys.cpu_info()[1].model)), Julia $VERSION).")
time_text(t) = t < 1000 ? @sprintf("%.3g μs", t) : @sprintf("%.3g ms", t / 1000)

"Horizontal bars with their value at the end: no axis, a colour for each bar."
function bars(theme, names, values; title, colors, text_of = time_text, kwargs...)
    n = length(names)
    p = base_plot(theme; title, legend = false, grid = false, xticks = false, xaxis = false, yticks = (1:n, names), yflip = true, ylims = (0.4, n + 0.6), xlims = (0, 1.35 * maximum(values)), tickfontsize = 10, kwargs...)
    bar!(p, 1:n, values; orientation = :horizontal, bar_width = 0.5, color = colors, linewidth = 0)
    for (i, x) in enumerate(values)
        annotate!(p, muladd(0.02, maximum(values), x), i, text(text_of(x), 10, theme.text, :left))
    end
    return p
end

save_themes("gradients") do theme
    packages = MEASURED["gradient"]["packages"]
    panels = map(enumerate(MEASURED["gradient"]["cases"])) do (k, case)
        names = reduce(vcat, [["$p, vector", "$p, pattern"] for p in packages])
        times = reduce(vcat, [[a, b] for (a, b) in zip(case["dense"], case["pattern"])])
        bars(theme, names, Float64.(times); title = case["formula"], colors = repeat([theme.quiet, theme.series[1]], length(packages)))
    end
    plot(panels...; layout = (1, 2), size = (820, 300), background_color = :transparent, left_margin = 10Plots.mm)
end

# the three sums of performance.md, by the functions of its @example block
let page = from_page(page_module("performance.md", "performance", :y), :with_loop, :with_vector, :with_pattern, :y)
    times = [1e6 * Base.invokelatest(() -> @belapsed($f($(page.y)))) for f in (page.with_loop, page.with_vector, page.with_pattern)]
    save_themes(theme -> bars(theme, ["loop", "vector of weights", "pattern"], times; title = "Time of a sum of 10,000 elements", colors = [theme.quiet, theme.quiet, theme.series[1]], size = (760, 190), left_margin = 8Plots.mm), "sums")
end
