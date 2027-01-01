# Documentation

The Documenter site, published with GitHub Pages from Actions (`DeployPage.yml`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | pages (Guides, Explanation and Reference), the addresses of the pages that are gone, `checkdocs = :exports`, assets copied from `etc/` |
| `figures.jl` | the picture of the home page (the weights of its code and the four stored values), the charts of `performance.md` |
| `src/assets/measurements.toml` | the measured times of the gradients |
| `formulas.jl` | Newton–Cotes weights, panel and composite errors generated with Symbolics for `theory.md`; checks that the composite weights are the patterns of the page |
| `references/docs_design.md` | the reader, the job of each page, the rules of the text and of the look |
| `references/public_api.md` | every exported name is documented |
| `references/workflows.md` | how to build the docs locally |

## Process

- The design files are identical copies across the rcalxrc08 packages: edit them together (`references/docs_design.md`).
- The gradient chart of `performance.md` draws `src/assets/measurements.toml`: write new measurements there.
- `ad.md` "Mooncake" follows `ext/MooncakeExt.jl`: the forward rules apply to device arrays only (`_is_primitive`, D-011);
  change the page with that condition (#34 measured the CPU alternative).
- A changed signature updates its docstring, the page that shows it and `references/public_api.md` in the same commit.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/PatternVectors.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

## Outputs

A site that builds with no warnings; doctests pass.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `ex`: `using Documenter, PatternVectors; doctest(PatternVectors; manual = false)` | pass |
