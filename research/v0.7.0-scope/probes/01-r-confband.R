# confband.mlt (mlt 1.8-4, R/confband.R) by hand, and what breaks.
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
source(file.path(here, "01-designs.R")); library(multcomp); library(mvtnorm)
tight <- function(...) adjusted_calpha(algorithm = GenzBretz(maxpts = 5e6, abseps = 1e-6), ptol = 1e-5, ...)

cat("== 1. by hand: K points, X = model.matrix, est = X b, se = sqrt diag XVX', calpha = qmvt(df = 0)\n")
for (nm in c("bsbs", "ohbs")) {
  m <- get(nm); nd <- d[1, ]; K <- 20
  q <- mkgrid(m, n = K)[["y"]]; N <- nd[rep(1, K), ]; N$y <- q
  X <- model.matrix(m$model$model, data = N); V <- vcov(m)
  S <- X %*% V %*% t(X); se <- sqrt(diag(S)); est <- drop(X %*% coef(m))
  set.seed(3); cb <- confband(m, newdata = nd, K = K)
  set.seed(3); ca <- qmvt(.95, df = 0, corr = cov2cor(as.matrix(S)), tail = "both.tails")$quantile
  cat(nm, "grid = support ends:", all.equal(range(q), sup), " calpha", ca, " rank(S)", qr(S)$rank, "of", K,
      " max|diff|", max(abs(cb[, -1] - cbind(est, est - ca * se, est + ca * se))), "\n")
}
cat("== 2. back-transform: endpoints are transformed, not swapped\n")
set.seed(3); s1 <- confband(bsbs, newdata = d[1, ], K = 5, type = "survivor"); print(round(s1, 4))
cat("lwr > upr rows (survivor):", sum(s1[, "lwr"] > s1[, "upr"]), "of 5\n")
cat("== 3. level is not passed on\n")
w <- function(...) { set.seed(3); r <- confband(bsbs, newdata = d[1, ], K = 5, ...); r[3, "upr"] - r[3, "lwr"] }
cat("width at level .50/.95/.99:", w(level = .5), w(level = .95), w(level = .99), "\n")
cat("== 4. several rows: a list, one critical value per row, cheat lost\n")
set.seed(3); r2 <- confband(bsbs, newdata = d[1:2, ], K = 5, cheat = 40)
cat("class", class(r2), " rows per curve with cheat = 40:", sapply(r2, nrow), " single row:",
    nrow(confband(bsbs, newdata = d[1, ], K = 5, cheat = 40)), "\n")
cat("== 5. calpha: Monte Carlo spread over 20 calls and K dependence\n")
cal <- function(m, i, K, f = adjusted_calpha()) {
  q <- mkgrid(m, n = K)[["y"]]; N <- d[rep(i, K), ]; N$y <- q
  X <- model.matrix(m$model$model, data = N)
  attr(confint(glht(parm(coef(m), vcov(m)), linfct = X), calpha = f)$confint, "calpha")
}
for (nm in c("bsbs", "ohbs")) { m <- get(nm); set.seed(1)
  c20 <- replicate(20, cal(m, 1, 20))
  cat(nm, "K=20 default: mean", mean(c20), "sd", sd(c20), "range", range(c20), "\n")
  for (K in c(5, 20, 50, 200)) cat("   K =", K, " calpha", replicate(3, cal(m, 1, K)), "\n")
}
cat("== 6. scaled models and tram objects\n")
try_("confband(bsbs_z)", confband(bsbs_z, newdata = d[1, ]))
try_("confband(ohbs_z)", confband(ohbs_z, newdata = d[1, ]))
t0 <- BoxCox(y | s ~ x1, data = d, order = 3); t1 <- BoxCox(y | 0 + s ~ 1, data = d, order = 3)
try_("confband(tram y|s~x1)", confband(t0, newdata = d[1, ]))
try_("confband(tram y|s~1)", confband(t1, newdata = d[1, ]))
try_("confband(as.mlt(tram y|s~x1))", confband(as.mlt(t0), newdata = d[1, ]))
# If vcov were symmetrised, would confband be right on a scaled fit? It uses X b, not h.
Xz <- model.matrix(bsbs_z$model$model, data = d); cf <- coef(bsbs_z)
h <- -residuals(bsbs_z); h <- residuals(bsbs_z)  # Normal: -psi(h) = h
cat("scaled: max|X b - h| =", max(abs(drop(Xz %*% cf) - h)), "(X b is not the transformation)\n")
cat("vcov asymmetry (scaled):", max(abs(vcov(bsbs_z) - t(vcov(bsbs_z)))), "\n")
cat("== 7. plot.tram(confidence=)\n")
pdf(NULL)
nd <- data.frame(s = factor(c("a", "b", "c")), x1 = 0, y = 1)
try_("plot(tram y|s~x1, baseline, band)", plot(t0, newdata = nd, which = "baseline only", confidence = "band", K = 10))
try_("plot(tram y|s~x1, baseline, interval)", plot(t0, newdata = nd, which = "baseline only", confidence = "interval", K = 10))
try_("plot(tram y|s~x1, distribution, band)", plot(t0, newdata = nd, which = "distribution", type = "distribution", confidence = "band", K = 10))
