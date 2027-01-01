# Documentation design

_The Documenter site: who reads it, what each page is for, how it looks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## The reader

A Julia programmer with long vectors that have a few values, such as quadrature weights or signs that alternate. They write for a GPU or differentiate their code, where a loop with an index is not an option.

What the package does, in the order the home page shows it, each with code and its result:

1. A function runs once for each value, however long the vector is.
2. A broadcast with a normal array is one loop on the device of that array.
3. A gradient has the size of the pattern.

## The pages

One job for each page ([Diataxis](https://diataxis.fr)). `make.jl` has their order.

| Page | The question it answers |
|:--|:--|
| `index.md` | What is it, and is it for me? |
| `usage.md` | Which pattern, and how do I use it or add one? |
| `ad.md` | Which differentiation package, and what does its gradient mean? |
| `performance.md` | When do I gain time? |
| `theory.md` | Why is it right? All the mathematics, with its proofs |
| `api.md` | Reference |

An address never disappears: `make.jl` leads the old `patterns/` to `usage/#New-patterns`. Keep that heading.

## Rules for the content and the look

They are those of FinancialCalibrator.jl, in its `references/docs_design.md`: the answer first, plain English, no internal names nor issue numbers, a table only for a lookup with two or three columns, one picture on the home page. For this package:

- It is not about finance: an example is an integral or a sum that every programmer knows.
- A statement of the theory is `!!! theorem "…"`, and its proof `!!! details "Proof"`.

## How it is built

- `formulas.jl` generates the formulas of the quadrature rules with Symbolics, and checks that the weights are the patterns of the page. No derived formula is typed by hand.
- `figures.jl` draws the picture of the home page (an SVG written by hand, from the vector of its `@example` block), the chart of the gradients, and the chart of the sums, which it times itself with the functions of `performance.md`.
- The measured times of the gradients are in `src/assets/measurements.toml`, with the machine, the version and the date. They come from `benchmark/docs_tables.jl`: run it on an idle machine, edit the file, and the chart follows.
- `style.css`, `site.css`, `home.css`, `figures.css`, `theme.js` and `page.js` are identical in the docs of all the rcalxrc08 packages: edit them together.
- The logo and the favicon are in `etc/`, and `make.jl` copies them.
- Local preview: `CI=true julia --project=docs docs/make.jl`, two minutes, then serve `docs/build` over HTTP. `DeployPage.yml` publishes the site from Actions.
