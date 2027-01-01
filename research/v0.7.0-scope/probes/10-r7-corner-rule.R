# R7: monotonicity "at the corners" (sumconstr = TRUE) with interacting = ~ u + I(u^2).
# h' is evaluated inside support(y) x range(u) through R's own predict(deriv = c(y = 1)),
# and h itself on the same grid (size of the drop), next to the slack of R's constraint rows.
suppressMessages({library(mlt)})
cat("mlt", as.character(packageVersion("mlt")), "basefun", as.character(packageVersion("basefun")), "\n")
look <- function(lab, d, fo, order, dist = "Normal", resp = "y", tight = FALSE, sum = TRUE, sup = c(0, 1)) {
  v <- numeric_var("y", support = sup, bounds = c(-Inf, Inf)); u <- numeric_var("u", support = c(0, 1))
  ib <- as.basis(fo, data = data.frame(u = c(0, 1)))
  W <- NULL
  op <- if (tight) mltoptim(auglag = list(maxtry = 5, eps = 1e-10, itmax = 5000L, method = "BFGS", maxit = 5000L, kkt2.check = FALSE), abstol = 1e-10, reltol = 1e-12) else mltoptim()
  m <- withCallingHandlers(mlt(ctm(Bernstein_basis(v, order = order, ui = "increasing"), interacting = ib, todistr = dist, sumconstr = sum), data = d, optim = op),
        warning = function(w) { W <<- c(W, conditionMessage(w)); invokeRestart("muffleWarning") })
  uu <- (0:100) / 100; yy <- seq(sup[1], sup[2], length.out = 401); g <- expand.grid(y = yy, u = uu)
  cf <- coef(m); hp <- matrix(c(predict(m$model$model, newdata = g, coef = cf, deriv = c(y = 1))), 401)
  h <- matrix(c(predict(m$model$model, newdata = g, coef = cf)), 401)
  drop <- max(apply(h, 2, function(z) max(cummax(z) - z))); p <- m$model$todistr$p(h); pd <- max(apply(p, 2, function(z) max(cummax(z) - z)))
  ui <- attr(model.matrix(m$model$model, data = g[1:2, ]), "constraint"); sl <- min(ui$ui %*% cf - ui$ci)
  w <- which(hp == min(hp), arr.ind = TRUE)[1, ]
  dat <- if (is.numeric(d$y)) min(predict(m$model$model, newdata = d, coef = cf, deriv = c(y = 1))) else NA
  cat(sprintf("%-46s conv %d logLik %.5f | min h' %9.4f at y=%.2f u=%.2f | h' < 0 on %4.1f%% | drop in h %.4f, in CDF %.4f | min constraint slack %.1e | min h' at data %.3g | warnings: %s\n",
      lab, m$convergence, c(logLik(m)), min(hp), yy[w[1]], uu[w[2]], 100 * mean(hp < 0), drop, pd, sl, dat, if (is.null(W)) "none" else paste(W, collapse = "; ")))
  invisible(m)
}
Q <- ~ u + I(u^2)
set.seed(12); n <- 300; u <- runif(n)
# two clusters whose distance is largest at u = 0.5, with overlap so that no region is empty
b <- rbinom(n, 1, .5); half <- .25 * (1 - (2 * u - 1)^2)
y <- .5 + ifelse(b == 1, half, -half) + rnorm(n, sd = .08); y <- pmin(pmax(y, .01), .99)
d <- data.frame(y = y, u = u)
look("exact, two clusters at mid u, order 6", d, Q, 6)
look("  same, abstol 1e-10, reltol 1e-12", d, Q, 6, tight = TRUE)
look("  same, order 10", d, Q, 10)
look("  same, order 6, logistic", d, Q, 6, dist = "Logistic")
look("  same, sumconstr = FALSE", d, Q, 6, sum = FALSE)
look("  same, ~ u (corner rule exact)", d, ~ u, 6)
set.seed(1); yn <- pnorm(rnorm(n, sd = .8) + u); dn <- data.frame(y = yn, u = u)
look("exact, smooth effect, order 6", dn, Q, 6)
suppressMessages(library(survival)); cy <- runif(n, .1, .9); dc <- data.frame(u = u); dc$y <- Surv(pmin(y, cy), y <= cy)
look("right-censored, two clusters, order 6", dc, Q, 6)
look("  same, abstol 1e-10, reltol 1e-12", dc, Q, 6, tight = TRUE)
