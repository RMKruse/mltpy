# Which Hessian does R return for a stram, and is it the observed information?
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
source(file.path(here, "01-designs.R")); library(sandwich)
set.seed(2); d$ti <- exp(y); d$ev <- ifelse(d$ti > quantile(d$ti, .9), 1, rbinom(n, 1, .8)); d$S <- Surv(d$ti, d$ev)
run <- function(lab, f, FUN = Coxph) {
  m <- suppressWarnings(FUN(f, data = d, order = 3)); em <- as.mlt(m); cf <- coef(em)
  gr <- function(b) colSums(estfun(em, parm = setNames(b, names(cf))))
  J <- numDeriv::jacobian(gr, cf)
  J2 <- sapply(seq_along(cf), function(i) { e <- replace(numeric(length(cf)), i, 1e-5); (gr(cf + e) - gr(cf - e)) / 2e-5 })
  O <- optimHess(cf, function(b) -as.numeric(logLik(em, parm = setNames(b, names(cf)))), gr)
  H <- as.matrix(Hessian(em))
  cat(lab, "\n  parameters", length(cf), " converged", em$convergence, " scaleparm", em$scaleparm, " |gradient|", max(abs(gr(cf))), "\n")
  for (nm in c("H", "J", "O")) { X <- get(nm); cat(sprintf("  %-28s rel.err vs central diff %.1e  asymmetry %.1e  min eig %.3g\n",
      c(H = "Hessian() as R returns it", J = "numDeriv jacobian of score", O = "optimHess")[nm], max(abs(X - J2)) / max(abs(J2)), max(abs(X - t(X))), min(eigen((X + t(X)) / 2)$values))) }
  se <- function(X) sqrt(diag(solve((X + t(X)) / 2)))[length(cf) - (1:0)]
  cat("  SE of the last two coefficients: R vcov", suppressWarnings(sqrt(diag(vcov(em))))[length(cf) - (1:0)], "  central diff", se(J2), "\n")
  B <- cbind(cf[1:4], cf[1:4] + cf[5:8], cf[1:4] + cf[9:12]); cat("  smallest baseline increment per stratum:", apply(B, 2, function(v) min(diff(v))), "\n")
}
run("Coxph S | s ~ x1 | z (censored)", S | s ~ x1 | z)
run("Coxph S | s ~ 1 | z (censored)", S | s ~ 1 | z)
run("BoxCox y | s ~ x1 | z (exact)", y | s ~ x1 | z, BoxCox)
