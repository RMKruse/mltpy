# residuals.mlt / estfun.mlt on interacting models. Usage: Rscript 01-r-residuals.R <out.json>
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
out <- commandArgs(TRUE)[1]
source(file.path(here, "01-designs.R")); library(jsonlite); library(sandwich)
eq <- function(a, b) max(abs(a - b))

cat("== 1. exact rows: r = w * -psi(h); psi = f'/f at the final h (Normal: r = w*h, Logistic: r = w*(2F-1))\n")
hof <- function(m, data) {            # h by hand, scale factor outside the interacting block
  Y <- model.matrix(m$model$model, data = data); A <- attr(Y, "Assign")[2, ]; cf <- coef(m)
  sc <- A == "bscaling"; g <- if (any(sc)) drop(Y[, sc, drop = FALSE] %*% cf[sc]) else 0
  drop(Y[, !sc] %*% cf[!sc]) * exp(.5 * g)
}
w <- rep(1:3, length.out = n)
mk <- function(...) suppressWarnings(mlt(ctm(...), data = d, weights = w))
fits <- list(bsbs = bsbs, ohbs = ohbs, bsbs_z = bsbs_z, ohbs_z = ohbs_z,
             bsbs_w = mk(By(), interacting = Bx, todistr = "Normal"),
             bsbs_zw = mk(By(), interacting = Bx, scaling = Bz, todistr = "Normal"),
             bsbs_logis = fit(By(), interacting = Bx, todistr = "Logistic"),
             bsbs_mev = fit(By(), interacting = Bx, todistr = "MinExtrVal"))
psi <- list("normal" = function(h) h, "logistic" = function(h) 2 * plogis(h) - 1,
            "minimum extreme value" = function(h) exp(h) - 1)
res <- list(data = as.list(d), sup = sup, w = w)
for (nm in names(fits)) { m <- fits[[nm]]; h <- hof(m, d); r <- residuals(m)
  hand <- weights(m) * psi[[m$todistr$name]](h)
  scl <- residuals(m, what = "scaling")
  # scaling residual by hand: w * .5 * (-psi(h) h ... ) = .5 * w * (psi h - 1) with psi = -d log f/dh
  hs <- .5 * weights(m) * (psi[[m$todistr$name]](h) * h - 1)
  cat(sprintf("%-11s |r - hand| %.1e  sum(r) %+.4f   |scaling - hand| %.1e  sum %+.4f\n",
              nm, eq(r, hand), sum(r), eq(scl, hs), sum(scl)))
  res[[nm]] <- list(coef = unname(coef(m)), resid = unname(r), scaling = unname(scl), h = unname(h),
                    vcov = unname(as.matrix(vcov(m))), hess = unname(as.matrix(Hessian(m))),
                    loglik = as.numeric(logLik(m)), dist = m$todistr$name)
}
writeLines(toJSON(res, digits = I(17), matrix = "rowmajor", auto_unbox = TRUE), out)

cat("== 2. sign: estfun columns sum to 0 at the MLE and estfun = d(-loglik)/dtheta\n")
g <- numDeriv::grad(function(b) -as.numeric(logLik(bsbs, parm = b)), coef(bsbs) + .01)
cat("|colSums(estfun) - grad(-loglik)|:", eq(colSums(estfun(bsbs, parm = coef(bsbs) + .01)), g), "\n")

cat("== 3. what = 'scaling' without a scaling term but with a shift term (scale_shift = FALSE)\n")
m  <- suppressWarnings(mlt(ctm(By(), interacting = Bs, shifting = ~ x1, data = d), data = d))
mz <- suppressWarnings(mlt(ctm(By(), interacting = Bs, shifting = ~ x1, scaling = ~ z, data = d), data = d))
cf <- coef(mz); cf[] <- c(coef(m), 0); coef(mz) <- cf      # same model, gamma = 0
cat("same shifting residuals:", eq(residuals(m), residuals(mz)), "\n")
cat("scaling residuals, no-scaling fit vs same model with gamma = 0:", eq(residuals(m, what = "scaling"), residuals(mz, what = "scaling")), "\n")
ms <- suppressWarnings(mlt(ctm(By(), interacting = Bs, shifting = ~ x1, scale_shift = TRUE, data = d), data = d))
mzs <- suppressWarnings(mlt(ctm(By(), interacting = Bs, shifting = ~ x1, scaling = ~ z, scale_shift = TRUE, data = d), data = d))
cf <- coef(mzs); cf[] <- c(coef(ms), 0); coef(mzs) <- cf
cat("  the same with scale_shift = TRUE:", eq(residuals(ms, what = "scaling"), residuals(mzs, what = "scaling")), "\n")
sh <- d$x1 * coef(m)["x1"]
cat("  difference explained by psi * shift / 2:",
    eq(residuals(m, what = "scaling") - residuals(mz, what = "scaling"), .5 * residuals(m) * sh), "\n")

cat("== 4. censored rows on interacting models\n")
b <- d$y
ev <- rep(1:5, length.out = n)       # exact, right, left, interval, truncated exact
yy <- R(ifelse(ev %in% c(1, 5), b, NA), cleft = ifelse(ev == 2, b, ifelse(ev == 3, -Inf, ifelse(ev == 4, b - .3, NA))),
        cright = ifelse(ev == 2, Inf, ifelse(ev == 3, b, ifelse(ev == 4, b + .3, NA))),
        tleft = ifelse(ev == 5, sup[1] - .5, NA))
dc <- d; dc$y <- yy
for (base in c("Normal", "Logistic")) for (sc in c(FALSE, TRUE)) {
  mod <- if (sc) ctm(By(), interacting = Bx, scaling = Bz, todistr = base) else ctm(By(), interacting = Bx, todistr = base)
  mc <- try_(paste("fit censored+truncated", base, "scaled", sc), mlt(mod, data = dc))
  if (is.null(mc)) next
  H <- function(v) { e <- dc; e$y <- v; hof(mc, e) }
  P <- mc$todistr$p; D <- mc$todistr$d
  hh <- H(b); lo <- H(b - .3); up <- H(b + .3); tl <- H(rep(sup[1] - .5, n))
  ps <- psi[[mc$todistr$name]]
  # exact -psi, right f/S, left -f/F, interval -(f_u - f_l)/(F_u - F_l), left-truncated exact -psi - f(t)/S(t)
  hand <- ifelse(ev == 1, ps(hh), ifelse(ev == 2, D(hh) / (1 - P(hh)), ifelse(ev == 3, -D(hh) / P(hh),
          ifelse(ev == 4, -(D(up) - D(lo)) / (P(up) - P(lo)), ps(hh) - D(tl) / (1 - P(tl))))))
  r <- residuals(mc)
  for (k in 1:5) cat("   type", c("exact", "right", "left", "interval", "trunc")[k],
                     " max|r - hand|", eq(r[ev == k], hand[ev == k]), "\n")
  cat("   sum(r) =", sum(r), "\n")
}

cat("== 5. newdata: weights and offset of the fit are dropped\n")
off <- .3 * d$x1
mo <- suppressWarnings(mlt(ctm(By(), interacting = Bx), data = d, offset = off, weights = w))
cat("residuals(fit) vs residuals(newdata = training data):", eq(residuals(mo), residuals(mo, newdata = d)), "\n")
cat("  same without offset/weights:", eq(residuals(bsbs), residuals(bsbs, newdata = d)), "\n")
cat("  equals -psi(h) without offset, unweighted:", eq(residuals(mo, newdata = d), hof(mo, d)), "\n")
try_("residuals(bsbs_z, newdata = d[1:5,])", residuals(bsbs_z, newdata = d[1:5, ]))
try_("residuals(bsbs_z, newdata, what='scaling')", residuals(bsbs_z, newdata = d[1:5, ], what = "scaling"))
try_("residuals(bsbs, newdata, what='scaling')", residuals(bsbs, newdata = d[1:5, ], what = "scaling"))
try_("estfun(bsbs, newdata = d[1:5,])", estfun(bsbs, newdata = d[1:5, ]))
try_("logLik(mo, newdata = d)", logLik(mo, newdata = d))
cat("logLik(mo)", logLik(mo), " logLik(mo, newdata = d)", logLik(mo, newdata = d), "\n")
cat("== 6. zero weights stay in, as 0\n")
w0 <- replace(rep(1, n), 1:3, 0); m0 <- suppressWarnings(mlt(ctm(By(), interacting = Bx), data = d, weights = w0))
print(residuals(m0)[1:5]); cat("length", length(residuals(m0)), "\n")
cat("== 7. Cox-Snell / PIT come from predict()\n")
cs <- predict(bsbs, newdata = d, type = "cumhazard"); u <- predict(bsbs, newdata = d, type = "distribution")
cat("cumhazard = -log(1 - PIT):", eq(cs, -log1p(-u)), " KS p of PIT:", ks.test(u, "punif")$p.value, "\n")
try_("predict(bsbs_z, newdata = d, 'distribution')", predict(bsbs_z, newdata = d, type = "distribution"))
