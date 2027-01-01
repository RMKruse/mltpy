# R6: Hessian with a right-censored row where F(h) = 1 in double precision; the floored
# interval score. R8: .Laplace$p(lower.tail = FALSE, log.p = TRUE).
suppressMessages({library(tram); library(survival)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "\n")
cat("--- R6a: one late right-censored row\n")
set.seed(5); n <- 60; y <- rnorm(n, 5); cens <- rep(FALSE, n)
f <- function(late, dist = "Normal") {
  d <- data.frame(r = NA); d <- data.frame(id = 1:(n + 1)); d$y <- Surv(c(y, late), c(!cens, FALSE))
  v <- numeric_var("y", support = c(1, 9), bounds = c(-Inf, Inf))
  m <- ctm(as.basis(~ y, data = data.frame(y = 1), ui = matrix(c(0, 1), 1), ci = 0), todistr = dist)
  o <- mlt(m, data = d, dofit = FALSE, theta = c("(Intercept)" = -5, y = 1), scaleparm = FALSE)
  p <- c("(Intercept)" = -5, y = 1); o$coef[] <- p
  H <- o$hessian(p, weights = rep(1, n + 1)); s <- colSums(o$score(p, weights = rep(1, n + 1)))
  c(h = late - 5, ll_row = o$logliki(p, weights = rep(1, n + 1))[n + 1], score_row = o$score(p, weights = rep(1, n + 1))[n + 1, 1], H11 = H[1, 1])
}
hz <- function(h, dist) switch(dist, Normal = exp(dnorm(h, log = TRUE) - pnorm(h, lower.tail = FALSE, log.p = TRUE)), Logistic = plogis(h), MinExtrVal = exp(h))
for (dist in c("Normal", "Logistic", "MinExtrVal")) for (h in c(2, 3, 3.5, 3.7, 4, 5, 8, 8.2, 8.3, 9, 37)) {
  r <- try(f(5 + h, dist), silent = TRUE); if (inherits(r, "try-error")) { cat(dist, h, "ERROR", r); next }
  cat(sprintf("%-10s h %5.1f  1-F = %.1e  logLik row %10.4g  R score row %9.4g (exact %9.4g)  Hessian[1,1] %s\n", dist, h,
    switch(dist, Normal = 1 - pnorm(h), Logistic = 1 - plogis(h), MinExtrVal = 1 - (1 - exp(-exp(h)))), r["ll_row"], r["score_row"], -hz(h, dist), format(r["H11"], digits = 5))) }
cat("eps^(1/3) =", .Machine$double.eps^(1/3), "\n")
cat("\n--- R6b: does a fit reach it? Coxph, long follow-up of one censored patient\n")
set.seed(8); n <- 200; t <- rexp(n, .2); cn <- runif(n, 0, 10); tm <- pmin(t, cn); ev <- t <= cn
d <- data.frame(g = factor(rep(0:1, n / 2))); d$S <- Surv(c(tm[-n], 60), c(ev[-n], FALSE))
for (o in c(1, 6)) { m <- try(suppressWarnings(Coxph(S ~ g, data = d, order = o, bounds = c(0, Inf), support = c(0.1, 10))), silent = TRUE)
  mm <- as.mlt(m); hh <- tail(mm$trafo(coef(mm), weights = rep(1, n))$trleft, 1)
  v <- try(vcov(m), silent = TRUE); cat("order", o, " h of the late row", hh, " NaN in Hessian:", anyNA(Hessian(mm)), " vcov():", if (inherits(v, "try-error")) trimws(v) else format(v), "\n") }
cat("\n--- R8\n"); L <- mlt:::.Laplace()
cat("p(1, lower.tail = FALSE, log.p = TRUE): "); print(L$p(1, lower.tail = FALSE, log.p = TRUE)); cat("the other three:", L$p(1), L$p(1, lower.tail = FALSE), L$p(1, log.p = TRUE), "\n")
set.seed(1); x <- rnorm(50, 3); D <- function(...) { d <- data.frame(id = 1:50); d$x <- Surv(...); d }
v <- numeric_var("x", support = c(0, 6), bounds = c(-Inf, Inf)); M <- ctm(Bernstein_basis(v, order = 3, ui = "increasing"), todistr = "Laplace")
try_ <- function(l, e) { r <- try(suppressWarnings(e), silent = TRUE); cat(sprintf("%-34s %s\n", l, if (inherits(r, "try-error")) paste("ERROR", trimws(sub("\n", " ", r))) else paste("logLik", format(c(logLik(r)), digits = 8), "conv", r$convergence))) }
try_("exact", mlt(M, data = data.frame(x = x)))
try_("right-censored (10 of 50)", mlt(M, data = D(x, rep(c(TRUE, TRUE, TRUE, TRUE, FALSE), 10))))
try_("left-censored (10 of 50)", mlt(M, data = D(x, rep(c(TRUE, TRUE, TRUE, TRUE, FALSE), 10), type = "left")))
try_("interval", mlt(M, data = D(x - .5, x + .5, type = "interval2")))
try_("exact, left-truncated at x - 1", mlt(M, data = D(x - 1, x, rep(TRUE, 50))))
