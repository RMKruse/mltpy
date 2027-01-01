# What works, fails or is wrong in R on interacting models (mlt 1.8.4, tram 1.4.7).
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
source(file.path(here, "01-designs.R")); library(sandwich); pdf(NULL)
set.seed(2); d$ti <- exp(y); d$ev <- ifelse(d$ti > quantile(d$ti, .9), 1, rbinom(n, 1, .8));  # latest rows are events, see 01-r-hessian-nan.R
 d$id <- rep(1:60, 5); d$S <- Surv(d$ti, d$ev)
q_ <- function(e) suppressWarnings(e)
M <- list(
  "ctm bs*bs" = bsbs, "ctm onehot*bs" = ohbs, "ctm bs*bs scaled" = bsbs_z, "ctm onehot*bs scaled" = ohbs_z,
  "BoxCox y|s~1" = q_(BoxCox(y | s ~ 1, data = d, order = 3)),
  "BoxCox y|s~x1" = q_(BoxCox(y | s ~ x1, data = d, order = 3)),
  "BoxCox y|s~1|z" = q_(BoxCox(y | s ~ 1 | z, data = d, order = 3)),
  "BoxCox y|s~x1|z" = q_(BoxCox(y | s ~ x1 | z, data = d, order = 3)),
  "Coxph S|s~x1" = q_(Coxph(S | s ~ x1, data = d, order = 3)),
  "Coxph S|s~x1|z" = q_(Coxph(S | s ~ x1 | z, data = d, order = 3)))
for (nm in names(M)) { m <- M[[nm]]; cat("\n#####", nm, " class", class(m)[1:2], " df", length(coef(as.mlt(m))), "\n")
  em <- as.mlt(m); is_t <- inherits(m, "tram"); cf <- coef(em)
  # Hessian against a numerical Jacobian of the analytical gradient, at the fit and at a shifted parm
  J <- function(p) numDeriv::jacobian(function(b) colSums(estfun(em, parm = setNames(b, names(cf)))), p)
  H0 <- as.matrix(Hessian(em)); J0 <- J(cf); p1 <- cf * 1.05; H1 <- as.matrix(Hessian(em, parm = p1)); J1 <- J(p1)
  cat(sprintf("Hessian rel.err at fit %.1e  at parm=1.05*coef %.1e  asymmetry %.1e  min eig %.2e\n",
      max(abs(H0 - J0)) / max(abs(J0)), max(abs(H1 - J1)) / max(abs(J1)), max(abs(H0 - t(H0))), if (all(is.finite(H0))) min(eigen((H0 + t(H0)) / 2)$values) else NaN))
  cat(sprintf("gradient at MLE %.1e\n", max(abs(Gradient(em)))))
  v <- try_("vcov (all coefficients)", vcov(em))
  if (is_t) { v2 <- try_("vcov (tram, shift/scale)", vcov(m)); if (!is.null(v2)) cat("   Schur vs full:", max(abs(v2 - v[rownames(v2), rownames(v2)])), "\n") }
  try_("sandwich", sandwich(em)); try_("vcovCL(cluster)", vcovCL(em, cluster = d$id))
  s1 <- try_("summary", summary(m)); if (is_t && !is.null(s1)) cat("   LRT", s1$LRstat, "df", s1$df, "\n")
  ci <- try_("confint (Wald)", confint(m)); if (!is.null(ci)) cat("   rows", nrow(ci), "\n")
  pr <- try_("profile", profile(m)); if (!is.null(pr)) try_("confint(profile)", { r <- confint(pr); if (anyNA(r)) stop("NA interval") ; r})
  try_("anova(m, m)", anova(m, m)); try_("AIC / BIC", c(AIC(m), BIC(m)))
  try_("logLik(newdata)", logLik(em, newdata = d[1:50, ]))
  nd <- d[1:3, ]; nq <- nd[, !names(nd) %in% c("y", "S")]
  p1 <- try_("predict(distribution, newdata with y)", predict(m, newdata = if ("S" %in% variable.names(em)) transform(nd, S = ti) else nd, type = "distribution"))
  try_("predict(distribution, q grid)", predict(m, newdata = nq, q = quantile(if (grepl("Cox", nm)) d$ti else d$y, 1:5 / 6), type = "distribution"))
  try_("predict(quantile)", predict(m, newdata = nq, type = "quantile", prob = .5))
  try_("simulate", simulate(m, newdata = nq, seed = 1))
  try_("plot(distribution)", if (is_t) plot(m, newdata = nq, which = "distribution", type = "distribution") else plot(m, newdata = nq, type = "distribution"))
  if (is_t) {
    try_("plot(QQ-PIT)", plot(m)); try_("plot(baseline only)", plot(m, newdata = nd, which = "baseline only"))
    if (!is.null(coef(m))) {
      try_("score_test(confint=FALSE)", score_test(m, confint = FALSE)); try_("PI", PI(m, newdata = nd)) }
  }
}
