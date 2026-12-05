# R orderly workflow

The R component of this work is an [orderly](https://mrc-ide.github.io/orderly/) project. Each folder in `src/` is a report that orderly runs in its own working directory.

The Python model outputs are already included in `src/process_sentiment_results/results/`, so you can run the full pipeline from this repository.

## Setup

Start R from within `R/` (e.g. `cd R && R`). This activates renv, which is set up by `R/.Rprofile` when R starts. Changing to `R/` with `setwd()` after starting R elsewhere won't activate it, and orderly would then run with your own package versions instead of those in `renv.lock`. In RStudio, open `R/` as a project (File > New Project > Existing Directory).

Package versions are managed with [renv](https://rstudio.github.io/renv/). To install them, run:

```r
renv::restore()
```

> **Note:** On Linux, packages are built from source, so you may need to install some system libraries first. `sf` needs GDAL, GEOS, and PROJ.
>
> The figures use the [Lato](https://fonts.google.com/specimen/Lato) font. Install it first (on Ubuntu, `sudo apt install fonts-lato`), or R falls back to a default font.

The results in the paper were produced with R 4.6.0 and orderly 2.0.3 on Ubuntu 26.04. Full package versions are in [`renv.lock`](renv.lock).

## Pipeline

`RQ1`, `RQ2`, and `RQ3` are named after the paper's three research questions.

```mermaid
flowchart LR
    python(["Python model outputs"])
    timing(["Raw timing logs"])

    python --> psr[["process_sentiment_results"]]
    timing --> pt[["process_timing"]]

    psr --> rq1[["RQ1<br>overall model performance"]]
    psr --> rq2[["RQ2<br>prompting strategy"]]
    psr --> rq3[["RQ3<br>cost and latency"]]
    pt --> rq3

    ds[["data_section"]]
```

| Report | Contents |
|---|---|
| `data_section` | Dataset summary and UK search terms |
| `process_sentiment_results` | Scores and counts from the raw model outputs |
| `RQ1` | Overall model performance |
| `RQ2` | Prompting strategy (type and language) |
| `RQ3` | Cost, latency, and output length |

## Running

Run these in an R session started from `R/` (see Setup). The first time, `orderly_init()` sets up orderly's metadata folder (`.outpack/`), which isn't part of the repo.

```r
library(orderly)
orderly_init()  # first time only
orderly_run("data_section")
orderly_run("process_sentiment_results")
orderly_run("process_timing")
orderly_run("RQ1")
orderly_run("RQ2")
orderly_run("RQ3")
```

Run `process_sentiment_results` before `RQ1`, `RQ2`, and `RQ3`, and run `process_timing` before `RQ3`. You can run `data_section` at any time.

## Outputs

Only the tables and figures used in the paper are saved. `data_section` and `RQ1`–`RQ3` write them to `outputs/tables/` and `outputs/figures/`. Some other numbers reported in the paper aren't saved to a file, but are printed when the relevant report runs.

Each filename starts with `tab_` or `fig_` followed by its number in the paper, e.g. `fig_2_RQ2_eng_vs_not_difference.pdf`. Appendix files start with `apx_`, e.g. `apx_tab_19_RQ1_best_model_no_NL_PL_results.tex`.

## Shared code

`shared/` contains code used by all reports:

- `load_data.R` loads the `process_sentiment_results` output
- `plotting.R` sets the ggplot theme and palettes
- `prompt_labels.R` sets the display names for prompts and models
