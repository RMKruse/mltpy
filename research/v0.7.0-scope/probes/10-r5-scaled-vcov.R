# R5: vcov() of scaled tram fits. Yardstick: Jacobian of R's own analytical gradient of the
# log-likelihood (Gradient(m, parm)), at the fitted coefficients, by numDeriv.
# A second yardstick: the covariance on the null space of the active rows, which a large
# penalty would approach.
suppressMessages({library(tram); library(numDeriv)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "\n")
set.seed(99); n <- 400
d <- data.frame(x = rnorm(n), z = runif(n), g = factor(sample(letters[1:2], n, TRUE)))
d$y <- d$x * .5 + exp(-.5 * d$z) * rnorm(n)
look <- function(lab, m) {
  mm <- as.mlt(m); th <- coef(mm)
  H <- Hessian(mm); G <- jacobian(function(p) { names(p) <- names(th); Gradient(mm, parm = p) }, th)
  q <- length(c(m$shiftcoef, m$scalecoef)); K <- length(th); idx <- match(c(m$shiftcoef, m$scalecoef), names(th))
  u <- attr(model.matrix(mm$model$model, data = d), "constraint"); U <- as.matrix(u$ui); slack <- drop(U %*% th - u$ci)
  act <- which(is.finite(slack) & slack < 1e-4)
  D <- H - G; pen <- 0
  if (length(act)) { A <- U[act, , drop = FALSE]
    # is D a multiple of rows' outer products? fit sigma per active row
    B <- sapply(seq_along(act), function(i) c(outer(A[i, ], A[i, ]))); f <- lm.fit(B, c((D + t(D)) / 2)); pen <- f$coefficients
    expl <- 1 - sum(f$residuals^2) / sum(((D + t(D)) / 2)^2) } else expl <- NA
  cat(sprintf("\n%s: active rows %d, max|H - true| / max|true| = %.2g, asymmetry %.1e", lab, length(act), max(abs(D)) / max(abs(G)), max(abs(H - t(H))) / max(abs(H))))
  if (length(act)) cat(sprintf("\n   H - true = sum sigma_i a_i a_i' over active rows: sigma %s, share explained %.4f", paste(signif(pen, 3), collapse = " "), expl))
  se <- function(V) suppressWarnings(sqrt(diag(V)))
  s_tram <- se(as.matrix(vcov(m))); s_true <- se(solve(G))[idx]
  cat(sprintf("\n   shift/scale SE: vcov(m) %s | true Hessian %s | ratio %s", paste(signif(s_tram, 4), collapse = " "), paste(signif(s_true, 4), collapse = " "), paste(signif(s_tram / s_true, 4), collapse = " ")))
  vb <- try(se(vcov(m, with_baseline = TRUE)), silent = TRUE)
  if (inherits(vb, "try-error")) { cat("\n   with_baseline = TRUE: ERROR", trimws(vb), "\n"); return(invisible()) }
  tb <- se(solve(G)); r <- vb / tb
  cat(sprintf("\n   baseline SE ratio vcov(with_baseline) / true Hessian: min %.3f max %.3f", min(r[-idx]), max(r[-idx])))
  if (length(act)) { Q <- qr.Q(qr(t(A)), complete = TRUE)[, -(1:qr(A)$rank), drop = FALSE]; nb <- se(Q %*% solve(t(Q) %*% G %*% Q) %*% t(Q))
    ok <- nb > 1e-8; cat(sprintf("\n   ... / null-space covariance: min %.3f max %.3f", min((vb / nb)[ok]), max((vb / nb)[ok]))) }
  cat("\n")
}
S <- function(...) suppressWarnings(BoxCox(..., data = d))
look("BoxCox y ~ x | z, order 2", S(y ~ x | z, order = 2))
look("BoxCox y ~ x | z, order 6", S(y ~ x | z, order = 6))
look("BoxCox y ~ x | z, order 10", S(y ~ x | z, order = 10))
look("BoxCox y | 0 + g ~ x | z, order 6", S(y | 0 + g ~ x | z, order = 6))
look("BoxCox y | g ~ x | z, order 6", S(y | g ~ x | z, order = 6))
look("Colr   y | 0 + g ~ x | z, order 8", suppressWarnings(Colr(y | 0 + g ~ x | z, data = d, order = 8)))
look("unscaled BoxCox y | 0 + g ~ x, order 6 (control)", S(y | 0 + g ~ x, order = 6))
cat("\nsame scaled model through mlt() (scaleparm default):\n")
m <- S(y | 0 + g ~ x | z, order = 6); mm <- suppressWarnings(mlt(as.mlt(m)$model, data = d)); th <- coef(mm)
cat("  scaleparm of mlt() default:", formals(mlt)$scaleparm, " max|H - true|/max|true|:",
    { G <- jacobian(function(p) { names(p) <- names(th); Gradient(mm, parm = p) }, th); max(abs(Hessian(mm) - G)) / max(abs(G)) }, "\n")
