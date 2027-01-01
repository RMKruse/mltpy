# Probe 08-12 (R side): mlt 1.8-4 on exponential one-hot strata: convergence, theta, SEs.
suppressPackageStartupMessages(library(mlt)); set.seed(0); n <- 300; s <- factor(sample(0:1, n, TRUE)); y <- rexp(n) * (1 + (s == 1))
vy <- numeric_var("y", support = c(0, 1.05 * max(y)), bounds = c(0, Inf)); d <- data.frame(y, s)
m <- mlt(ctm(Bernstein_basis(vy, order = 3, ui = "increasing"), interacting = as.basis(~ s - 1, data = d), todistr = "Exponential"), data = d)
cat("conv", m$convergence, "\n"); print(matrix(coef(m), 4)); print(matrix(sqrt(diag(vcov(m))), 4))
