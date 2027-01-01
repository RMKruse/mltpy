# R4: logistic PI() near 0 and for large arguments; conf.level in PI/OVL/TV/L1/ROC.
# Reference PI(b) = int F(z + b) f(z) dz, F, f standard logistic (adaptive quadrature),
# and the series 1/2 + b/6 for small b.
suppressMessages({library(tram); library(multcomp)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "\n")
ref <- function(b) integrate(function(z) plogis(z + b) * dlogis(z), -Inf, Inf, rel.tol = 1e-12)$value
cat(sprintf("%8s %14s %14s\n", "b", "PI(b)", "integral"))
for (b in c(1, .1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 3e-8, 1e-8, 1e-12, 1e-15, 1e-16, -1e-8, 30, 300, 354, 355, 360, 400, 709, 710, -400, -700, -746))
  cat(sprintf("%8.3g %14.7g %14.7g\n", b, PI(b), ref(b)))
b <- 10^seq(-9, 0, length.out = 2000)
e <- abs(PI(b) - (0.5 + b / 6)); ok <- b < 1e-2
cat("smallest b from which the error stays below 1e-6:", signif(b[max(which(e > 1e-6 & ok)) + 1], 2), "\n")
cat("first b > 0 with PI not finite:", { g <- seq(300, 720, .5); g[which(!is.finite(PI(g)))[1]] }, "\n")
cat("other links at 1e-8 and 400:\n"); for (l in c("normal", "minimum extreme value", "maximum extreme value"))
  cat(sprintf("  %-24s %.10f %.4f\n", l, PI(1e-8, link = l), PI(400, link = l)))
set.seed(3); n <- 200; d <- data.frame(g = factor(rep(0:1, n / 2)), x = runif(n)); d$y <- rlogis(n) + .8 * (d$g == "1") + d$x
m <- Colr(y ~ g + x, data = d, order = 4)
nd <- data.frame(g = factor(1, levels = 0:1), x = 0); r <- data.frame(g = factor(0, levels = 0:1), x = 0)
b <- coef(m)["g1"]; s <- sqrt(vcov(m)["g1", "g1"])
cat("\nconf.level (one contrast); own Wald limits at each level alongside\n")
for (l in c(.5, .8, .95, .99)) { a <- qnorm(1 - (1 - l) / 2); set.seed(1)
  p <- PI(m, newdata = nd, reference = r, conf.level = l); o <- OVL(m, newdata = nd, reference = r, conf.level = l)
  R <- attr(ROC(m, newdata = nd, reference = r, conf.level = l, prob = .3), "conf.band")
  cat(sprintf("conf.level %.2f PI (%.4f, %.4f) OVL (%.4f, %.4f) ROC(.3) (%.4f, %.4f) | expected PI (%.4f, %.4f)\n",
      l, p[, "lwr"], p[, "upr"], o[, "lwr"], o[, "upr"], R$lwr, R$upr, PI(-b - a * s), PI(-b + a * s))) }
p <- PI(m, newdata = nd, reference = r, conf.level = .95, level = .5)
cat(sprintf("level = 0.5 through ... : PI (%.4f, %.4f)\n", p[, "lwr"], p[, "upr"]))
cat("TV and L1 order of limits:", TV(m, newdata = nd, reference = r, conf.level = .95), "|", L1(m, newdata = nd, reference = r, conf.level = .95), "\n")
cat("\nReached from a fit? PI of two rows that differ by almost nothing:\n")
nd2 <- data.frame(g = r$g, x = 1e-8 / abs(coef(m)["x"])); cat("  PI =", PI(m, newdata = nd2, reference = r), "\n")
