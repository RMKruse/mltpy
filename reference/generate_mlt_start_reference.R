#!/usr/bin/env Rscript
# generate_mlt_start_reference.R — R's data-driven start, mlt:::.mlt_start,
# for the mltpy port (#239, ADR 0013).
#
# Each design is an exact-response shift (or covariate-free) model with a
# Bernstein basis. The script records the start before any lift onto
# exponential support rows (R has none): the constrained least squares
#
#   min ||sqrt(w) (M theta - Z)||^2 + 1e-8 ||theta||^2  s.t.  D theta_b >= sqrt(eps)
#
# with M = [B(y) | X] and Z = F^{-1}(min(0, log pstart)) - offset, where
# pstart is the weighted ECDF of the responses (mlt:::pstart, which ignores
# truncation bounds).
#
# Designs cover all seven base distributions, weights with a zero weight
# (one on the smallest response), offsets, ties, covariates, the
# covariate-free case and truncated responses.
#
# Run with:  Rscript reference/generate_mlt_start_reference.R
# Output:    reference/mlt_start/<design>.json, each holding `input`,
#            `expected`, `r_version` and `mlt_version`.

suppressPackageStartupMessages({
  library(mlt)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
out_dir <- file.path(dirname(normalizePath(script)), "mlt_start")
dir.create(out_dir, showWarnings = FALSE)

todistr <- c(
  normal = "Normal", logistic = "Logistic",
  min_extreme_value = "MinExtrVal", max_extreme_value = "MaxExtrVal",
  exponential = "Exponential", laplace = "Laplace", cauchy = "Cauchy"
)

write_design <- function(name, link, order, y, w = NULL, off = NULL,
                         X = NULL, tl = NULL, tr = NULL) {
  n <- length(y)
  w_r <- if (is.null(w)) rep(1, n) else w
  off_r <- if (is.null(off)) rep(0, n) else off
  a <- min(y) - 0.1 * diff(range(y))
  b <- max(y) + 0.1 * diff(range(y))
  if (link == "exponential") a <- 0
  yv <- numeric_var("y", support = c(a, b))
  B <- Bernstein_basis(yv, order = order, ui = "increasing")
  d <- data.frame(y = y)
  if (is.null(X)) {
    m <- ctm(B, todistr = todistr[[link]])
  } else {
    colnames(X) <- paste0("x", seq_len(ncol(X)))
    d <- cbind(d, X)
    m <- ctm(B, shifting = as.formula(paste("~", paste(colnames(X), collapse = "+"))),
             data = d, todistr = todistr[[link]])
  }
  yr <- if (is.null(tl) && is.null(tr)) {
    R(y)
  } else {
    R(y, tleft = if (is.null(tl)) NA else tl, tright = if (is.null(tr)) NA else tr)
  }
  # .mlt_start's model matrix cannot take a truncated response; truncation
  # enters through pstart only, which ignores the bounds.
  s <- mlt:::.mlt_start(model = m, data = d, y = R(y),
                        pstart = mlt:::pstart(yr, weights = w_r),
                        offset = off_r, weights = w_r)
  out <- list(
    input = list(
      link = link, order = order, support = c(a, b), y = y,
      weights = w, offset = off,
      X = if (is.null(X)) NULL else unname(X),
      trunc_lower = tl, trunc_upper = tr
    ),
    expected = list(start = unname(s)),
    r_version = R.version.string,
    mlt_version = as.character(packageVersion("mlt"))
  )
  writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"),
             file.path(out_dir, paste0(name, ".json")))
}

# 1. Normal: covariates, weights with a zero, offsets, ties (one decimal).
set.seed(2391)
n <- 40
X <- matrix(rnorm(2 * n), n, 2)
y <- round(1 + 0.5 * X[, 1] - 0.3 * X[, 2] + rnorm(n), 1)
w <- runif(n, 0.5, 2); w[3] <- 0
write_design("normal_x_weights_offset_ties", "normal", 6, y, w = w,
             off = rnorm(n, 0, 0.3), X = X)

# 2. Logistic: covariate-free, unit weights, no offset.
set.seed(2392)
write_design("logistic_plain", "logistic", 5, rlogis(30))

# 3. Minimum extreme value: covariates, heavy ties, integer weights.
set.seed(2393)
n <- 50
X <- matrix(rnorm(2 * n), n, 2)
y <- sample(seq(0, 3.5, by = 0.5), n, replace = TRUE)
write_design("min_extreme_value_x_heavy_ties_weights", "min_extreme_value", 6, y,
             w = sample(1:3, n, replace = TRUE), X = X)

# 4. Maximum extreme value: covariate-free, constant offset, a zero weight
#    on the smallest response (its pstart is 0, so its row drops).
set.seed(2394)
n <- 35
y <- rnorm(n, 2)
w <- runif(n, 0.5, 1.5); w[which.min(y)] <- 0
write_design("max_extreme_value_offset_zero_weight_min", "max_extreme_value", 4, y,
             w = w, off = rep(0.2, n))

# 5. Exponential: covariates and positive offsets, support (0, b).
set.seed(2395)
n <- 45
X <- matrix(rnorm(2 * n), n, 2)
write_design("exponential_x_offset", "exponential", 6, rexp(n, exp(0.3 * X[, 1])),
             off = runif(n, 0, 0.3), X = X)

# 6. Laplace: covariate-free, weights.
set.seed(2396)
n <- 30
write_design("laplace_weights", "laplace", 5, rnorm(n), w = runif(n, 0.2, 3))

# 7. Cauchy: one covariate.
set.seed(2397)
n <- 40
X <- matrix(rnorm(n), n, 1)
write_design("cauchy_x", "cauchy", 4, 0.5 * X[, 1] + rnorm(n), X = X)

# 8. Normal with two-sided truncation: pstart ignores the bounds.
set.seed(2398)
n <- 40
y <- runif(n, 0.05, 0.95)
write_design("normal_truncated", "normal", 4, y, tl = rep(0.01, n), tr = rep(0.99, n))
