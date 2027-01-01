# Reference for the exponential base: mlt's likelihood pieces written out, maximised by
# alabama::auglag with the support rule as explicit constraints (as ADR 0005, Decision 4).
# Usage: Rscript 02-r-exponential-explicit.R <outdir of 02-r-interaction-likelihoods.R>
suppressPackageStartupMessages({library(alabama); library(jsonlite)})
out <- commandArgs(TRUE)[1]; d <- read.csv(file.path(out, "right_scale_exponential.csv"))
write(d$x, file.path(out, "exp_x.txt"), ncolumns = 1)
m <- 5; bern <- function(t, m) sapply(0:m, function(k) dbinom(k, m, t))
e <- !is.na(d$exact); yy <- ifelse(e, d$exact, d$lower) / 10
A <- bern(yy, m); dA <- m * (cbind(0, bern(yy, m - 1)) - cbind(bern(yy, m - 1), 0)) / 10
S <- diag(3)[d$s + 1, ]; row <- function(M) do.call(cbind, lapply(1:3, function(k) M * S[, k]))
AA <- row(A); DD <- row(dA); D1 <- kronecker(diag(3), diff(diag(m + 1)))
fit <- function(shift, scale) {
  pq <- 18; nb <- pq + shift + scale; f <- function(t) if (scale) exp(.5 * d$z * t[nb]) else rep(1, nrow(d))
  sh <- function(t) if (shift) d$x * t[pq + 1] else 0
  nll <- function(t) { h <- AA %*% t[1:pq] * f(t) + sh(t); hp <- DD %*% t[1:pq] * f(t)
    if (any(hp[e] <= 0)) return(1e10); -sum(-h) - sum(log(hp[e])) }
  gr <- function(t) { ff <- f(t); u <- as.vector(AA %*% t[1:pq]) * ff; hp <- as.vector(DD %*% t[1:pq])
    g <- colSums(AA * ff) - colSums(DD[e, ] / hp[e])
    c(g, if (shift) sum(d$x), if (scale) sum(.5 * d$z * u) - sum(.5 * d$z[e])) }
  hin <- function(t) c(D1 %*% t[1:pq], as.vector(S %*% t[c(1, 7, 13)]) * f(t) + sh(t))
  best <- NULL
  for (o in 1:2) { p0 <- c(rep(seq(.1, 3, length = 6), 3), rep(0, shift + scale))
    r <- auglag(p0, nll, gr, hin = hin, control.outer = list(trace = FALSE, eps = 1e-9, itmax = 200, method = "BFGS"))
    if (is.null(best) || r$value < best$value) best <- r }
  list(theta = best$par, ll = -best$value, minhin = min(hin(best$par)), conv = best$convergence) }
r <- list(plain = fit(0, 0), scale = fit(0, 1), shiftscale = fit(1, 1))
print(sapply(r, function(z) c(ll = z$ll, minhin = z$minhin, conv = z$conv)), digits = 10)
write_json(r, file.path(out, "exp_explicit.ref"), digits = NA, auto_unbox = TRUE)
