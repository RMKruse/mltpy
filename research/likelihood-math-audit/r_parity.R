# #173 same-parameter R evaluation of the cases in results.json$r_inputs.
#
#   Rscript research/likelihood-math-audit/r_parity.R \
#     research/likelihood-math-audit/results.json \
#     research/likelihood-math-audit/r_results.json
#
# For each case an equivalent mlt model is built with dofit = FALSE and
# evaluated at the Python parameter vector (Bernstein | shift | scaling, the
# shift entering with a + sign in mlt::ctm).  The map is verified first:
# R's trafo at the exact rows must equal the independently computed
# h = h0 * exp(0.5 * Xs gamma) + X beta (offset excluded: mlt adds it in the
# likelihood, not in predict()).
suppressMessages({
  library(mlt)
  library(jsonlite)
  library(sandwich)
})
args <- commandArgs(trailingOnly = TRUE)
inp <- fromJSON(args[1], simplifyVector = FALSE)$r_inputs
num <- function(v) {
  if (is.null(v)) return(NULL)
  vapply(v, function(z) {
    if (is.character(z)) as.numeric(sub("inf", "Inf", z)) else as.numeric(z)
  }, 0)
}
mat <- function(m) if (is.null(m)) NULL else do.call(rbind, lapply(m, num))

out <- list()
for (cs in inp) {
  res <- list(id = cs$id)
  r <- tryCatch({
    ex <- num(cs$exact); lo <- num(cs$lower); up <- num(cs$upper)
    n <- length(ex)
    X <- mat(cs$X); Xs <- mat(cs$Xs)
    off <- num(cs$offset); w <- num(cs$weights); th <- num(cs$theta)
    sup <- num(cs$support)
    d <- data.frame(id = seq_len(n))
    if (!is.null(X)) { d$x1 <- X[, 1]; d$x2 <- X[, 2] }
    if (!is.null(Xs)) d$s1 <- Xs[, 1]
    cens <- is.na(ex)
    tl <- if (is.null(cs$tl)) NA else num(cs$tl)
    d$y <- R(object = ifelse(cens, NA, ex),
             cleft = ifelse(cens, lo, NA), cright = ifelse(cens, up, NA),
             tleft = tl)
    yv <- numeric_var("y", support = sup, bounds = c(-Inf, Inf))
    B <- Bernstein_basis(yv, order = cs$order, ui = "increasing")
    sh <- if (is.null(X)) NULL else ~ x1 + x2
    sc <- if (is.null(Xs)) NULL else ~ s1
    m0 <- ctm(B, shifting = sh, scaling = sc, todistr = cs$rdist, data = d)
    fit <- mlt(m0, data = d, weights = w, offset = off, dofit = FALSE)
    cf <- coef(fit)
    stopifnot(length(cf) == length(th))
    names(th) <- names(cf)
    coef(fit) <- th
    # map check at exact rows
    nd <- d[!cens, , drop = FALSE]
    nd$y <- ex[!cens]
    tr <- as.numeric(predict(fit, newdata = nd, type = "trafo"))
    res$coef_names <- names(cf)
    res$trafo_exact <- tr
    res$logLik <- as.numeric(logLik(fit, parm = th, w = w))
    res$score_sum <- tryCatch(colSums(estfun(fit, parm = th, w = w)), error = function(e) conditionMessage(e))
    res
  }, error = function(e) { res$error <- conditionMessage(e); res })
  out[[length(out) + 1]] <- r
}
writeLines(toJSON(list(
  r_version = R.version.string,
  mlt = as.character(packageVersion("mlt")),
  basefun = as.character(packageVersion("basefun")),
  variables = as.character(packageVersion("variables")),
  cases = out
), auto_unbox = TRUE, digits = NA), args[2])
