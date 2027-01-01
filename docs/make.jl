using Documenter, PatternVectors
# Documenter takes the logo and the favicon from the assets: etc/ holds the only copies, and git keeps no empty folder.
assets = mkpath(joinpath(@__DIR__, "src", "assets"))
for asset in ("logo.png", "favicon.ico")
    cp(joinpath(@__DIR__, "..", "etc", asset), joinpath(assets, asset), force = true)
end
# The figures and the key numbers of the home page are computed with the package, in a light and a dark variant (see
# figures.jl and assets/figures.css), in a module of their own.
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end
# The derived formulas are generated with Symbolics (formulas.jl, called by the @eval blocks of the pages), in a module
# of their own too.
module DocumentationFormulas
include(joinpath(@__DIR__, "formulas.jl"))
end
DocMeta.setdocmeta!(PatternVectors, :DocTestSetup, :(using PatternVectors); recursive = true)
makedocs(format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = "https://rcalxrc08.github.io/PatternVectors.jl/", assets = ["assets/favicon.ico", "assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/theme.js", "assets/page.js"], edit_link = "main"), repo = Remotes.GitHub("rcalxrc08", "PatternVectors.jl"), sitename = "PatternVectors.jl", modules = [PatternVectors], checkdocs = :exports, pages = [
    "Home" => "index.md",
    "Guides" => ["Use a pattern" => "usage.md", "Differentiate through a pattern" => "ad.md", "What you gain" => "performance.md"],
    "Explanation" => ["Patterns as linear maps" => "theory.md"],
    "Reference" => ["API" => "api.md"],
])
# The pages that are gone: their addresses lead to the page that has the subject now.
for (old, new) in ("patterns" => "https://rcalxrc08.github.io/PatternVectors.jl/usage/#New-patterns",)
    page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>This page moved</title><link rel="canonical" href="$new"><meta http-equiv="refresh" content="0; url=$new"><p>This page moved to <a href="$new">$new</a>.</p></html>"""
    write(joinpath(mkpath(joinpath(@__DIR__, "build", old)), "index.html"), page)
end
