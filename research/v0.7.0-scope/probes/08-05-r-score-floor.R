# Probe 08-05: R mlt 1.8-4 floors the probability in its censored score at .Machine$double.eps^(1/3).
# Its residuals()/estfun() are then not the derivative of its own logLik where S(h) < 6.06e-6,
# so a same-parameter R parity test for censored residuals must keep every row above that.
suppressPackageStartupMessages({library(mlt); library(survival)})
time <- c(1, 2, 3, 4, 4.5, 5); ev <- c(1, 1, 1, 0, 0, 0); n <- 6
vt <- numeric_var("S", support = c(0, 6), bounds = c(0, Inf))
B <- Bernstein_basis(vt, order = 2, ui = "increasing")
d <- data.frame(i = 1:n); d$S <- Surv(time, ev)
f <- mlt(ctm(B, todistr = "MinExtrVal"), data = d, dofit = FALSE)
th <- c(-3, 1.5, 4)
r <- f$score(th, weights = rep(1, n), Xmult = FALSE); if (is.matrix(r)) r <- r[, 1]
nd <- -(f$logliki(th + 1e-6) - f$logliki(th - 1e-6)) / 2e-6
print(data.frame(time, ev, logS = ifelse(ev == 0, f$logliki(th), NA), score = r, numeric = nd), digits = 6)
cat("floor .Machine$double.eps^(1/3) =", .Machine$double.eps^(1/3), " log =", log(.Machine$double.eps^(1/3)), "\n")
