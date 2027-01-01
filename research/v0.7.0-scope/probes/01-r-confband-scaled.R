# confband.mlt on scaled fits: runs, but its Estimate is X b, not h = (X0 b0) exp(z g / 2) + shift.
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
source(file.path(here, "01-designs.R"))
sh_z <- suppressWarnings(mlt(ctm(By(), shifting = ~ x1, scaling = ~ z, data = d, todistr = "Normal"), data = d))  # no interaction: same defect?
for (nm in c("bsbs_z", "ohbs_z")) for (z0 in c(0, 1.5)) {
  m <- get(nm); nd <- d[1, ]; nd$z <- z0
  set.seed(3); cb <- suppressWarnings(confband(m, newdata = nd, K = 5))
  N <- nd[rep(1, 5), ]; N$y <- cb[, "q"]; Y <- model.matrix(m$model$model, data = N); cf <- coef(m)
  g <- grepl("^scl|^z$", names(cf)); h <- drop(Y[, !g] %*% cf[!g]) * exp(.5 * z0 * cf[g])
  cat(sprintf("%s z=%.1f gamma=%.3f  max|Estimate - h| = %.3f\n", nm, z0, cf[g], max(abs(cb[, "Estimate"] - h))))
}
nd <- d[1, ]; nd$z <- 1.5; cb <- try_("shift + scaling, no interaction", confband(sh_z, newdata = nd, K = 5))
h <- predict(sh_z, newdata = nd, q = cb[, "q"], type = "trafo"); cat("  R's own predict(trafo) vs confband Estimate:", max(abs(h[is.finite(h)] - cb[is.finite(h), "Estimate"])), "\n")
for (f in c("y | s ~ 1 | z", "y | s ~ x1 | z")) { m <- suppressWarnings(BoxCox(as.formula(f), data = d, order = 3))
  try_(paste("confband(as.mlt(BoxCox", f, "))"), confband(as.mlt(m), newdata = d[1, ], K = 5)) }
