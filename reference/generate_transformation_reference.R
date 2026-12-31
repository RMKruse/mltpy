#!/usr/bin/env Rscript
# generate_transformation_reference.R — the transformation h(y|x) and its
# y-derivative h'(y|x) at a fixed theta, for mltpy's fitted-transformation
# module (#317).
#
# Each design is an unfitted mlt::ctm whose coefficients are set with
# `coef<-`, so no optimiser is involved. The shift layout (#317):
#
#   h(y | x_d, x_s) = a(y)' theta_b * exp(0.5 * x_s' gamma) + x_d' beta
#   h'(y | x_d, x_s) = a'(y)' theta_b * exp(0.5 * x_s' gamma)
#
# h comes from predict(type = "trafo") and h' from the same call with
# deriv = c(y = 1). The designs are a Bernstein basis without covariates,
# with a shift term, with shift and scaling terms, and a log-first
# Bernstein basis (mltpy's LogBernsteinBasis) with a shift term. Each
# evaluates at points inside the support and at both support ends. R's
# coefficient order (Bs, sft_, scl_) is mltpy's [theta_b | beta | gamma].
#
# The interaction layout (#320), h(y | x) = a(y)' Theta b(x), follows at
# the end of the script.
#
# Run with:  Rscript reference/generate_transformation_reference.R
# Output:    reference/transformation/<design>.json, each holding `input`,
#            `expected`, `r_version` and `mlt_version`.

suppressPackageStartupMessages({
  library(mlt)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)])
out_dir <- file.path(dirname(normalizePath(script)), "transformation")
dir.create(out_dir, showWarnings = FALSE)

write_design <- function(name, basis, order, support, theta_b, y,
                         beta = NULL, X = NULL, gamma = NULL, X_scale = NULL) {
  log_first <- basis == "log_bernstein"
  yv <- if (log_first) {
    numeric_var("y", support = support, bounds = c(0, Inf))
  } else {
    numeric_var("y", support = support)
  }
  B <- Bernstein_basis(yv, order = order, ui = "increasing",
                       log_first = log_first)
  nd <- data.frame(y = y)
  shifting <- NULL
  scaling <- NULL
  if (!is.null(X)) {
    colnames(X) <- paste0("x", seq_len(ncol(X)))
    nd <- cbind(nd, X)
    shifting <- as.formula(paste("~", paste(colnames(X), collapse = "+")))
  }
  if (!is.null(X_scale)) {
    colnames(X_scale) <- paste0("z", seq_len(ncol(X_scale)))
    nd <- cbind(nd, X_scale)
    scaling <- as.formula(paste("~", paste(colnames(X_scale), collapse = "+")))
  }
  m <- ctm(B, shifting = shifting, scaling = scaling, data = nd,
           todistr = "Normal")
  theta <- c(theta_b, beta, gamma)
  stopifnot(length(coef(m)) == length(theta))
  coef(m) <- theta
  h <- predict(m, newdata = nd, type = "trafo")
  h_prime <- predict(m, newdata = nd, type = "trafo", deriv = c(y = 1))
  out <- list(
    input = list(
      basis = basis, order = order, support = support, theta = theta,
      theta_b = theta_b, beta = beta, gamma = gamma, y = y,
      X = if (is.null(X)) NULL else unname(X),
      X_scale = if (is.null(X_scale)) NULL else unname(X_scale)
    ),
    expected = list(h = unname(drop(h)), h_prime = unname(drop(h_prime))),
    r_version = R.version.string,
    mlt_version = as.character(packageVersion("mlt"))
  )
  writeLines(
    toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null",
           matrix = "rowmajor"),
    file.path(out_dir, paste0(name, ".json"))
  )
}

# Bernstein, no covariates: h = h_0(y).
write_design(
  "bernstein_none", "bernstein", order = 4L, support = c(0, 10),
  theta_b = c(-2.1, -0.9, 0.2, 0.8, 2.3),
  y = c(0, 0.7, 3.3, 5, 9.1, 10)
)

# Bernstein with a two-column shift term.
write_design(
  "bernstein_shift", "bernstein", order = 3L, support = c(-1, 4),
  theta_b = c(-1.5, -0.4, 0.9, 1.7), beta = c(0.6, -1.2),
  y = c(-1, -0.3, 1.2, 2.8, 4),
  X = cbind(c(0.3, -1.1, 0.5, 2.0, 0), c(1, 0, -0.4, 0.25, 1.5))
)

# Bernstein with a shift term and a two-column scaling term.
write_design(
  "bernstein_shift_scale", "bernstein", order = 3L, support = c(0, 10),
  theta_b = c(-2, -0.5, 0.7, 1.9), beta = c(0.3, -0.8),
  gamma = c(0.6, -0.35),
  y = c(0, 2.5, 6.1, 8.8, 10),
  X = cbind(c(0.3, -1, 0.5, 1.4, -0.2), c(1, 2, 0, -0.5, 0.75)),
  X_scale = cbind(c(0.4, -0.2, 1, 0, -1.3), c(0.1, 0.9, -0.6, 0.3, 0.5))
)

# Log-first Bernstein (mltpy LogBernsteinBasis) with a one-column shift term.
write_design(
  "log_bernstein_shift", "log_bernstein", order = 3L, support = c(0.5, 20),
  theta_b = c(-2, -0.5, 0.7, 1.9), beta = c(0.45),
  y = c(0.5, 1.3, 4, 11.7, 20),
  X = cbind(c(0.3, -1, 0.5, 2.2, -0.6))
)

# ---------------------------------------------------------------------------
# The interaction layout (#320): h(y | x, x_s) = a(y)' Theta b(x) *
# exp(0.5 * x_s' gamma), with a Bernstein y-basis a and a Bernstein x-basis
# b. R orders the interacting coefficients with the y-index fastest
# (Bs1(y):Bs1(x), Bs2(y):Bs1(x), ...), that is c(Theta) (column-major);
# mltpy's theta is [vec_C(Theta) | gamma] (row-major), written as `theta`.
# There is no scaled design: in mlt 1.8.4, predict() on an interacting ctm
# with a scaling term stops in predict.cbind_bases ("'length = 2' in
# coercion to 'logical(1)'"), with or without deriv, for one or two scaling
# columns. mltpy's tests check the scale factor analytically against this
# unscaled R reference.
# ---------------------------------------------------------------------------

write_interaction <- function(name, order_y, support_y, order_x, support_x,
                              Theta, y, x) {
  yv <- numeric_var("y", support = support_y)
  xv <- numeric_var("x", support = support_x)
  By <- Bernstein_basis(yv, order = order_y, ui = "increasing")
  Bx <- Bernstein_basis(xv, order = order_x, ui = "none")
  nd <- data.frame(y = y, x = x)
  m <- ctm(By, interacting = Bx, data = nd, todistr = "Normal")
  stopifnot(length(coef(m)) == length(Theta))
  coef(m) <- c(Theta)
  h <- predict(m, newdata = nd, type = "trafo")
  h_prime <- predict(m, newdata = nd, type = "trafo", deriv = c(y = 1))
  out <- list(
    input = list(
      basis = "interaction", order_y = order_y, support_y = support_y,
      order_x = order_x, support_x = support_x,
      theta = c(t(Theta)), Theta = Theta, y = y, x = x
    ),
    expected = list(h = unname(drop(h)), h_prime = unname(drop(h_prime))),
    r_version = R.version.string,
    mlt_version = as.character(packageVersion("mlt"))
  )
  writeLines(
    toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null",
           matrix = "rowmajor"),
    file.path(out_dir, paste0(name, ".json"))
  )
}

# Bernstein y (order 3) x Bernstein x (order 2), at both support ends.
write_interaction(
  "interaction_bernstein", order_y = 3L, support_y = c(0, 10),
  order_x = 2L, support_x = c(-1, 2),
  Theta = rbind(c(-2.0, -1.4, -2.6), c(-0.5, 0.1, -0.9),
                c(0.7, 1.2, 0.3), c(1.9, 2.8, 1.1)),
  y = c(0, 1.7, 4.2, 6.6, 9.3, 10),
  x = c(-1, 0.4, 1.1, 2, -0.3, 0.75)
)
