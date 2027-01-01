# Probe 08-08 (R side): mlt 1.8-4 on a stratum with one exact observation and on an unused level.
suppressPackageStartupMessages(library(mlt)); set.seed(0)
y <- c(rnorm(50), 0.3); vy <- numeric_var("y", support = c(-3.5, 3.5)); B <- Bernstein_basis(vy, order = 4, ui = "increasing")
d <- data.frame(y = y, s = factor(c(rep(0, 50), 1)))
m <- mlt(ctm(B, interacting = as.basis(~ s - 1, data = d), todistr = "Normal"), data = d)
cat("stratum of 1: convergence", m$convergence, "logLik", format(as.numeric(logLik(m)), digits = 8), "\n"); print(matrix(coef(m), 5))
d <- data.frame(y = y[1:50], s = factor(rep(0:1, 25), levels = 0:2))
m <- try(mlt(ctm(B, interacting = as.basis(~ s - 1, data = d), todistr = "Normal"), data = d))
if (!inherits(m, "try-error")) { cat("unused level: convergence", m$convergence, "\n"); print(matrix(coef(m), 5)); print(try(sqrt(diag(vcov(m)))[11:15])) }
