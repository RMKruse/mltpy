# Correlation matrices of confband.mlt grids + R critical values -> JSON for 01-py-calpha.py
# Usage: Rscript 01-r-calpha-export.R <out.json>
a <- commandArgs(FALSE); here <- dirname(sub("--file=", "", grep("--file=", a, value = TRUE)))
out <- commandArgs(TRUE)[1]
source(file.path(here, "01-designs.R")); library(mvtnorm); library(jsonlite)
bs6 <- fit(By(6L), interacting = Bx, todistr = "Normal")
hi <- GenzBretz(maxpts = 2e6, abseps = 1e-7)
res <- list()
for (nm in c("bsbs", "ohbs", "bs6")) for (K in c(5, 20, 50)) {
  m <- get(nm); q <- mkgrid(m, n = K)[["y"]]; N <- d[rep(1, K), ]; N$y <- q
  X <- model.matrix(m$model$model, data = N); V <- vcov(m)
  set.seed(3); S <- as.matrix(X %*% V %*% t(X)); R <- cov2cor(S)
  def <- replicate(20, qmvt(.95, df = 0, corr = R, tail = "both.tails")$quantile)
  t0 <- proc.time()[3]
  # exact-as-possible root: tight Genz-Bretz cdf, common random numbers, uniroot
  f <- function(c) { set.seed(9); pmvnorm(rep(-c, K), rep(c, K), corr = R, algorithm = hi) - .95 }
  ref <- uniroot(f, c(2, 4), tol = 1e-7)$root
  err <- attr(pmvnorm(rep(-ref, K), rep(ref, K), corr = R, algorithm = hi), "error")
  res[[paste0(nm, "_K", K)]] <- list(K = K, X = X, V = V, coef = coef(m), q = q, ref = ref, cdf_err = err,
                                     def_mean = mean(def), def_sd = sd(def), def_range = range(def))
  cat(nm, K, "ref", ref, "cdf err", err, "default mean/sd", mean(def), sd(def), "time", proc.time()[3] - t0, "\n")
}
writeLines(toJSON(res, digits = I(17), matrix = "rowmajor", auto_unbox = TRUE), out)
