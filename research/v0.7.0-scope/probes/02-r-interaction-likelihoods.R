# What does R mlt do on interacting models with censored, truncated, shifted,
# scaled and fixed-coefficient data?  Fits each case on one small stratified
# design and writes data, theta, logLik, score and Hessian for
# 02-prototype-parity.py.
#
# Run: Rscript 02-r-interaction-likelihoods.R <outdir>
# mlt 1.8-4, basefun 1.2-6.

suppressPackageStartupMessages({
  library(mlt); library(basefun); library(variables); library(survival)
  library(jsonlite); library(sandwich)
})
out <- commandArgs(trailingOnly = TRUE)[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

n <- 180
set.seed(702)
s <- factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c"))
x <- runif(n, -1, 1)
z <- rnorm(n)
u <- runif(n)                       # interacting continuous covariate
y0 <- 3 + 1.2 * qlogis(runif(n)) * c(.6, .8, 1)[s] + c(0, .7, 1.2)[s] + .5 * x
y0 <- pmin(pmax(y0, .3), 9.7)
cen <- runif(n, 1, 9)
a <- 0; b <- 10; M <- 5
yv <- numeric_var("y", support = c(a, b), bounds = c(a, b))
By <- Bernstein_basis(yv, order = M, ui = "increasing")
Bs <- as.basis(~ 0 + s, data = data.frame(s = s))
Bu <- Bernstein_basis(numeric_var("u", support = c(0, 1)), order = 2)

resp <- function(kind) {
  ex <- y0; lo <- hi <- tl <- tr <- rep(NA_real_, n)
  if (kind %in% c("right", "rightLT")) {
    i <- cen < y0; ex[i] <- NA; lo[i] <- cen[i]; hi[i] <- Inf
  }
  if (kind == "left") {
    i <- cen > y0 & cen < 5; ex[i] <- NA; lo[i] <- -Inf; hi[i] <- cen[i]
  }
  if (kind %in% c("interval", "intervalT")) {
    k <- rep_len(1:5, n)            # exact / left-open / right-open / 2 finite
    i <- k == 2; ex[i] <- NA; lo[i] <- -Inf; hi[i] <- pmin(y0[i] + .5, 9.9)
    i <- k == 3; ex[i] <- NA; lo[i] <- pmax(y0[i] - .5, .1); hi[i] <- Inf
    i <- k > 3;  ex[i] <- NA; lo[i] <- floor(y0[i]); hi[i] <- ceiling(y0[i])
  }
  if (kind == "rightLT") tl <- pmin(y0, cen) * .3
  if (kind == "exactT") { tl <- pmax(y0 - 2.5, 0); tr <- pmin(y0 + 3, 10) }
  if (kind == "intervalT") {
    # A subset of B: truncate finite intervals and exact rows only
    fin <- is.na(lo) | (is.finite(lo) & is.finite(hi))
    tl[fin] <- .2 * floor(y0[fin]); tr[fin] <- 10
    tl[!fin] <- -Inf; tr[!fin] <- Inf
  }
  list(R = R(object = ex, cleft = lo, cright = hi, tleft = tl, tright = tr),
       df = data.frame(exact = ex, lower = lo, upper = hi, tl = tl, tr = tr))
}

cases <- list(
  exact_normal         = list("exact",    "Normal"),
  right_mev            = list("right",    "MinExtrVal"),
  left_normal          = list("left",     "Normal"),
  interval_logistic    = list("interval", "Logistic"),
  exactT_normal        = list("exactT",   "Normal"),
  rightLT_mev          = list("rightLT",  "MinExtrVal"),
  intervalT_logistic   = list("intervalT","Logistic"),
  exact_shift_normal   = list("exact",    "Normal",     shift = TRUE),
  right_shift_mev      = list("right",    "MinExtrVal", shift = TRUE),
  interval_shift_maxev = list("interval", "MaxExtrVal", shift = TRUE),
  rightLT_shift_mev    = list("rightLT",  "MinExtrVal", shift = TRUE),
  right_scale_normal   = list("right",    "Normal",     scale = TRUE),
  right_shiftscale_mev = list("right",    "MinExtrVal", shift = TRUE, scale = TRUE),
  interval_shiftscale_logistic =
                         list("interval", "Logistic",   shift = TRUE, scale = TRUE),
  rightLT_scale_mev    = list("rightLT",  "MinExtrVal", scale = TRUE),
  right_exponential    = list("right",    "Exponential"),
  right_scale_exponential = list("right", "Exponential", scale = TRUE),
  right_laplace        = list("right",    "Laplace"),
  interval_cauchy      = list("interval", "Cauchy"),
  right_bern_mev       = list("right",    "MinExtrVal", inter = "u"),
  right_bern_shift_mev = list("right",    "MinExtrVal", inter = "u", shift = TRUE)
)

opt <- mltoptim(abstol = 1e-12, reltol = 1e-12)
for (nm in names(cases)) {
  k <- cases[[nm]]
  r <- resp(k[[1]])
  d <- data.frame(s = s, x = x, z = z, u = u); d$y <- r$R
  m <- ctm(By, interacting = if (identical(k$inter, "u")) Bu else Bs,
           shifting = if (isTRUE(k$shift)) ~ x,
           scaling = if (isTRUE(k$scale)) ~ z,
           data = d, todistr = k[[2]])
  w <- character()
  f <- withCallingHandlers(try(mlt(m, data = d, optim = opt), silent = TRUE),
         warning = function(e) { w <<- c(w, conditionMessage(e));
                                 invokeRestart("muffleWarning") })
  if (inherits(f, "try-error")) { cat(sprintf("%-30s ERROR %s\n", nm, f)); next }
  cf <- coef(f)
  # a second, strictly interior point: every column more increasing, beta/gamma moved
  q <- if (identical(k$inter, "u")) 3 else 3
  P <- M + 1
  pt <- cf
  pt[1:(P * q)] <- cf[1:(P * q)] * .9 + rep(seq(0, .5, length.out = P), q)
  if (length(cf) > P * q) pt[(P * q + 1):length(cf)] <- cf[(P * q + 1):length(cf)] + .07
  ev <- function(p) {
    H <- try(Hessian(f, parm = p), silent = TRUE)
    list(theta = unname(p), ll = c(logLik(f, parm = p)),
         score = unname(colSums(estfun(f, parm = p))),
         hessian = if (inherits(H, "try-error")) NULL else unname(as.matrix(H)))
  }
  V <- try(vcov(f), silent = TRUE)
  write_json(list(case = nm, dist = k[[2]], kind = k[[1]],
                  shift = isTRUE(k$shift), scale = isTRUE(k$scale),
                  inter = if (is.null(k$inter)) "s" else k$inter,
                  support = c(a, b), order = M, names = names(cf),
                  convergence = f$convergence, warnings = w,
                  mle = ev(cf), interior = ev(pt),
                  vcov = if (inherits(V, "try-error")) NULL else unname(V)),
             file.path(out, paste0(nm, ".json")), digits = NA, auto_unbox = TRUE,
             null = "null")
  write.csv(cbind(r$df, s = as.integer(s) - 1, x = x, z = z, u = u),
            file.path(out, paste0(nm, ".csv")), row.names = FALSE)
  cat(sprintf("%-30s n_exact=%3d  ll=%.8f  conv=%d  npar=%d  |score|max=%.1e%s\n",
      nm, sum(!is.na(r$df$exact)), logLik(f), f$convergence, length(cf),
      max(abs(colSums(estfun(f)))), if (length(w)) paste0("  WARN: ", w[1]) else ""))
}
cat("R", as.character(getRversion()), "mlt", as.character(packageVersion("mlt")),
    "basefun", as.character(packageVersion("basefun")), "\n")
