# Which R methods are references for scaled stratified models (stram)?
# Issue #127. Run: Rscript research/scaled-interaction-scope/probe_stram.R
#
# Observed with R 4.6.1, mlt 1.8.4, tram 1.4.7 (2026-12-06):
#   residuals():  works; equals -psi(h) at the final scaled h (estfun check
#                 below agrees to ~1e-15).
#   vcov():       asymmetric (max |V - t(V)| ~ 0.015): optimHess at the fit.
#   confband():   refuses ("'vcov' is not a symmetric matrix").
#   predict():    errors ("'length = 2' in coercion to 'logical(1)'").
#   Unscaled stratified residuals sum to ~0 at the MLE; scaled ones do not
#   (~ -2.07): the artificial intercept sits outside the scale factor.

suppressPackageStartupMessages({
  library(tram)
  library(mlt)
})

set.seed(1)
n <- 200
s <- factor(sample(c("a", "b"), n, TRUE))
z <- rnorm(n)
y <- rnorm(n, sd = exp(0.3 * z)) + (s == "b")
d <- data.frame(y = y, s = s, z = z)

fit <- suppressWarnings(BoxCox(y | s ~ 1 | z, data = d))
fit0 <- BoxCox(y | s ~ 1, data = d)
cat("class:", class(fit), "\n")

r <- residuals(fit)
cat("scaled residual sum:", sum(r), "\n")
cat("unscaled residual sum:", sum(residuals(fit0)), "\n")

# Normal link: -psi(h) = h, so r should be the final scaled h. estfun is the
# score of the negative log-likelihood; its gamma column is
# -0.5 * z * (1 - h^2) for exact normal rows.
ef <- sandwich::estfun(as.mlt(fit))
g <- ef[, ncol(ef)]
cat("estfun gamma column:", colnames(ef)[ncol(ef)], "\n")
cat("max |estfun_gamma + 0.5 z (1 - r^2)|:", max(abs(g + 0.5 * z * (1 - r^2))), "\n")

v <- vcov(as.mlt(fit))
cat("vcov asymmetry:", max(abs(v - t(v))), "\n")

nd <- d[1:2, c("s", "z")]
cb <- try(confband(as.mlt(fit), newdata = d[1, , drop = FALSE], K = 20))
cat("confband ok:", !inherits(cb, "try-error"), "\n")
pr <- try(predict(fit, newdata = nd, q = c(-1, 0, 1), type = "distribution"))
cat("predict ok:", !inherits(pr, "try-error"), "\n")

cat("R", as.character(getRversion()), "mlt", as.character(packageVersion("mlt")),
    "tram", as.character(packageVersion("tram")), "\n")
