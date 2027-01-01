# Hessian.mlt is NaN when a right-censored row has F(h) = 1 in double precision.
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
source(file.path(here, "01-designs.R"))
d$ti <- exp(y); d$ev <- rbinom(n, 1, .8); d$S <- Surv(d$ti, d$ev)
nan <- function(m) sum(is.nan(as.matrix(Hessian(as.mlt(m)))))
q <- suppressWarnings
for (f in list(S ~ x1, S | s ~ x1)) {
  m <- q(Coxph(f, data = d, order = 3)); e <- d; e$S <- d$ti
  h <- predict(as.mlt(m), newdata = e, type = "trafo")          # h at the censoring time
  F <- 1 - exp(-exp(h)); bad <- d$ev == 0 & F == 1
  cat(deparse(f), ": NaN entries", nan(m), " censored rows with F(h) == 1:", sum(bad), " their h:", round(h[bad], 2), " loglik", logLik(m), "\n")
  if (any(bad)) {
    m2 <- q(Coxph(f, data = d[!bad, ], order = 3)); cat("   refit without them: NaN entries", nan(m2), "\n")
    try_("   vcov", vcov(m)); try_("   summary", summary(m)); try_("   confint", confint(m)); try_("   profile", profile(m))
  }
}
