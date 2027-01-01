# R1, R2: confband() and its `level`; confband() on scaled fits.
# Reference for "right": h at new data through R's OWN likelihood code
# (mlt(model, newdata, dofit = FALSE)$trafo), and by hand from the coefficients.
# Run: Rscript 10-r12-confband.R ; R_LIBS=<rlib19> Rscript 10-r12-confband.R
suppressMessages({library(mlt); library(tram); library(multcomp)})
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "\n")
set.seed(4711)
n <- 500
d <- data.frame(x = runif(n), z = runif(n), g = factor(sample(c("a", "b"), n, TRUE)))
d$y <- with(d, 2 + x + 0.5 * (g == "b") + exp(-0.6 * z) * rnorm(n))
vy <- numeric_var("y", support = range(d$y), bounds = c(-Inf, Inf))
By <- Bernstein_basis(vy, order = 4, ui = "increasing")

cat("\n--- R1: level\n")
m0 <- mlt(ctm(By, interacting = as.basis(~ g - 1, data = d), todistr = "Normal"), data = d)
nd0 <- data.frame(g = d$g[1])
for (l in c(.5, .8, .95, .99)) {
  set.seed(1); b <- confband(m0, newdata = nd0, level = l)
  se <- (b[, "upr"] - b[, "lwr"]) / 2
  X <- model.matrix(m0$model$model, data = cbind(nd0[rep(1, 20), , drop = FALSE], y = b[, "q"]))
  s <- sqrt(diag(X %*% vcov(m0) %*% t(X)))
  cat(sprintf("level %.2f  half-width/se = %.4f\n", l, mean(se / s)))
}
G <- glht(parm(coef(m0), vcov(m0)), linfct = X)
for (l in c(.5, .8, .95, .99)) { set.seed(1)
  cat(sprintf("confint.glht at level %.2f: calpha = %.4f\n", l, attr(confint(G, level = l)$confint, "calpha"))) }
set.seed(1); b <- confband(m0, newdata = nd0, level = .5, calpha = univariate_calpha())
cat("workaround calpha= passes through: ratio", mean((b[, "upr"] - b[, "lwr"]) / 2 / s), "(level 0.5 asked; qnorm(.975) = 1.96)\n")

cat("\n--- R2: scaled fits. max |confband estimate - h|\n")
truth <- function(m, nd) {                # h from R's likelihood code, not predict()
  mm <- as.mlt(m)
  s <- mlt(mm$model, data = nd, dofit = FALSE, theta = coef(mm), scaleparm = FALSE)
  unname(s$trafo(coef(mm), weights = rep(1, nrow(nd)))$trex)
}
one <- function(lab, m, nd) {
  b <- try(suppressWarnings(confband(m, newdata = nd)), silent = TRUE)
  if (inherits(b, "try-error")) {
    cat(sprintf("%-46s ERROR: %s\n", lab, trimws(sub("\n", " ", sub(".*: *\n? *", "", b))))); return(invisible())
  }
  g <- nd[rep(1, nrow(b)), , drop = FALSE]; g$y <- b[, "q"]
  h <- try(truth(m, g), silent = TRUE)
  if (inherits(h, "try-error")) { cat(lab, "truth failed:", h, "\n"); return(invisible()) }
  p <- try(c(predict(as.mlt(m), newdata = nd, q = b[, "q"], type = "trafo")), silent = TRUE)
  pd <- if (inherits(p, "try-error")) "predict() errors" else sprintf("|predict - h| %.1e", max(abs(p - h)))
  cat(sprintf("%-46s max|band est - h| %.4f  h outside band %2d/20  %s\n", lab,
      max(abs(b[, "Estimate"] - h)), sum(h < b[, "lwr"] | h > b[, "upr"]), pd))
}
sx <- as.basis(~ x, data = d, remove_intercept = TRUE)
sz <- as.basis(~ z, data = d, remove_intercept = TRUE)
ig <- as.basis(~ g - 1, data = d)
M <- list(
  "mlt  y"            = ctm(By, todistr = "Normal"),
  "mlt  y + shift"    = ctm(By, shifting = sx, todistr = "Normal"),
  "mlt  y:g"          = ctm(By, interacting = ig, todistr = "Normal"),
  "mlt  y | scale"    = ctm(By, scaling = sz, todistr = "Normal"),
  "mlt  y + shift | scale"   = ctm(By, shifting = sx, scaling = sz, todistr = "Normal"),
  "mlt  y:g | scale"         = ctm(By, interacting = ig, scaling = sz, todistr = "Normal"),
  "mlt  y:g + shift | scale" = ctm(By, interacting = ig, shifting = sx, scaling = sz, todistr = "Normal"))
for (z in c(0, 1)) {
  nd <- data.frame(x = 0.3, z = z, g = d$g[1])
  cat("z =", z, "\n")
  for (k in names(M)) one(k, suppressWarnings(mlt(M[[k]], data = d)), nd)
}
cat("\n--- tram classes, z = 1\n")
nd <- data.frame(x = 0.3, z = 1, g = d$g[1])
d$t <- with(d, exp(y / 2)); d$S <- d$t
T <- list(
  "Lm     y ~ x"          = function() Lm(y ~ x, data = d),
  "Lm     y ~ x | z"      = function() Lm(y ~ x | z, data = d),
  "Lm     y ~ 1 | z"      = function() Lm(y ~ 1 | z, data = d),
  "Lm     y | g ~ x | z"  = function() Lm(y | g ~ x | z, data = d),
  "BoxCox y ~ x | z, order 2"  = function() BoxCox(y ~ x | z, data = d, order = 2),
  "BoxCox y ~ x | z, order 6"  = function() BoxCox(y ~ x | z, data = d, order = 6),
  "BoxCox y | g ~ x | z, order 6" = function() BoxCox(y | g ~ x | z, data = d, order = 6),
  "BoxCox y | 0+g ~ x | z, order 2" = function() BoxCox(y | 0 + g ~ x | z, data = d, order = 2),
  "Colr   y ~ x | z, order 2"  = function() Colr(y ~ x | z, data = d, order = 2),
  "Coxph  y ~ x | z, order 2"  = function() Coxph(y ~ x | z, data = d, order = 2, log_first = FALSE),
  "Coxph  y ~ x | z, order 6"  = function() Coxph(y ~ x | z, data = d, order = 6, log_first = FALSE),
  "Lehmann y ~ x | z, order 6" = function() Lehmann(y ~ x | z, data = d, order = 6))
for (k in names(T)) {
  m <- try(suppressWarnings(T[[k]]()), silent = TRUE)
  if (inherits(m, "try-error")) { cat(k, "fit failed", m); next }
  mm <- as.mlt(m); u <- attr(model.matrix(mm$model$model, data = d[1:2, ]), "constraint")
  H <- Hessian(mm); asym <- max(abs(H - t(H))) / max(abs(H))
  cat(sprintf("   [asymmetry of Hessian %.1e, max|H| %.1e]\n", asym, max(abs(H))))
  one(paste(k, "(tram)"), m, nd)
  one(paste(k, "(as.mlt)"), mm, nd)
}
