# #259 R reference: mlt 1.8.4's default fit on the exact, unscaled,
# untruncated, n <= 1000 Laplace shift cells, as an F reference (not a gate).
#
#   python measure.py --export-r <dir>
#   Rscript r_reference.R <dir> results/r_reference.json
#
# F = -logLik / W (W = n, or the sum of weights). mltpy's beta is negated
# relative to R's shifting coefficients; F does not depend on that sign.
suppressPackageStartupMessages({
  library(mlt)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
out <- args[2]
cells <- fromJSON(file.path(dir, "cells.json"), simplifyVector = FALSE)
res <- lapply(cells, function(cell) {
  d <- read.table(file.path(dir, paste0(cell$case, ".txt")), header = TRUE)
  sup <- unlist(cell$support)
  b <- Bernstein_basis(numeric_var("y", support = sup), order = cell$order,
                       ui = "increasing")
  m <- ctm(b, shifting = ~ x1 + x2, data = d, todistr = "Laplace")
  w <- if ("w" %in% names(d)) d$w else rep(1, nrow(d))
  t0 <- proc.time()[["elapsed"]]
  fit <- try(mlt(m, data = d, weights = w), silent = TRUE)
  el <- proc.time()[["elapsed"]] - t0
  if (inherits(fit, "try-error")) {
    return(list(case = cell$case, error = as.character(fit), time_s = el))
  }
  list(
    case = cell$case,
    F = -as.numeric(logLik(fit)) / sum(w),
    convergence = fit$convergence,
    theta = unname(coef(fit)),
    time_s = el
  )
})
env <- list(
  r = R.version.string,
  mlt = as.character(packageVersion("mlt")),
  basefun = as.character(packageVersion("basefun"))
)
write_json(list(env = env, fits = res), out, auto_unbox = TRUE, digits = NA,
           pretty = TRUE)
