# Documentation design

_The site design shared by the docs of all the rcalxrc08 packages._ (Layer 3 reference.)

- Documenter site, published with GitHub Pages from Actions (`DeployPage.yml`).
- The design is shared by the docs of all the rcalxrc08 packages (identical copies of `src/assets/{style,site,home,figures}.css`, `theme.js` (the theme of the system, unless the reader picks one), `page.js`: edit them together). Its rules (2026-12-28): text at about 75 characters a
  line, code, tables, figures and formulas across the column (lines of code up to about 90 characters, or they scroll); one colour for links, inline code without colour; no numbers, chips or strips of links by hand (`page.js` lists the
  sections of a page on the right of a wide screen); table headers as they are written, never in capitals; statements as `!!! theorem "…"` or `!!! definition "…"`, a long proof or table as `!!! details "…"`; the home page is what it
  is, how to start, the mathematics in short, then the rest.
- The theory is one page, `theory.md`: a pattern as a linear map of its values, the broadcasts, the reductions and the gradients as theorems, and the weights of the quadrature rules. The page of the new patterns is a section of `usage.md` (2026-12-28).
- `index.md` is the landing page; `docs/figures.jl` (a module of its own in `make.jl`) draws its hero (every pattern as
  a strip of cells, read from the vectors; palette and colour helpers from `docs/surface.jl`), the gradient chart of
  `performance.md`'s table (static data: update both together) and `hero_stats()` for the stat tiles; figures go to
  `docs/src/assets/figures/` (git-ignored).
- The logo and favicon live in `etc/` and are copied by `make.jl`.
- Markdown tables need `|:--|`: plain `|---|` columns are right-aligned.
- Derived formulas are generated with Symbolics at build time (`docs/formulas.jl`, a module `DocumentationFormulas` of
  its own in `make.jl`, called by `@eval` blocks), from the package's own functions, and each is checked numerically
  against the package before it is shown (as in VibratoMonteCarlo.jl): no derived formula is typed by hand.
