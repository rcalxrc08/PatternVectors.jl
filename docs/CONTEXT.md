# Documentation

The Documenter site, published with GitHub Pages from Actions (`DeployPage.yml`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | pages, `checkdocs = :exports`, assets copied from `etc/` |
| `figures.jl` | the home page figures (every pattern as a strip of cells), the gradient chart of `performance.md`, `hero_stats()` |
| `surface.jl` | palette and colour helpers used by `figures.jl` |
| `formulas.jl` | Newton–Cotes weights, panel and composite errors generated with Symbolics for `usage.md`; checks that the composite weights are the patterns of the page |
| `references/docs_design.md` | the shared site design, table alignment, what is static data |
| `references/public_api.md` | every exported name is documented |
| `references/workflows.md` | how to build the docs locally |

## Process

- The design files are identical copies across the rcalxrc08 packages: edit them together (`references/docs_design.md`).
- The gradient chart of `performance.md` is static data in `figures.jl`: update the table and the chart together.
- A changed signature updates its docstring, the page that shows it and `references/public_api.md` in the same commit.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/PatternVectors.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR is capped at 0.73.27 in `Project.toml`: from 0.73.28 (0.73.29 included), once a process has drawn a few
  figures, GR draws new colours with its colormap's (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210), closed as fixed in 0.73.29, which still does it;
  checked 2026-12-11). Remove the cap when a GR release draws `docs/figures.jl` in the theme colours.

## Outputs

A site that builds with no warnings; doctests pass.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `ex`: `using Documenter, PatternVectors; doctest(PatternVectors; manual = false)` | pass |
