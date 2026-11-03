# #183 same-parameter R evaluation of results.json$r_inputs.
#
#   Rscript research/likelihood-math-corpus/r_corpus.R \
#     research/likelihood-math-corpus/results.json \
#     research/likelihood-math-corpus/r_results.json
#
# Interaction cases: mlt::ctm(response = Bernstein(y), interacting =
# Bernstein(x) or full one-hot factor(x), scaling = ~ s1) with dofit = FALSE,
# evaluated at the Python parameter vector mapped to R's order.  The map is
# not assumed: R's coefficient order is checked to be y-fastest (column-major
# on the (p, q) matrix) by comparing predict(type = "trafo") at the exact rows
# with the independently computed h (offset excluded).
#
# Polr cases: tram::Polr(..., model_only = TRUE) fitted with mlt(dofit =
# FALSE).  Python theta = [cutpoints | beta]; tram's shift is negative, so
# R parm = [cutpoints | -beta].  The map is checked by the trafo at the
# observed levels against the independent theta_k - x'beta(R).
suppressMessages({
  library(mlt)
  library(tram)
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

# dofit = FALSE objects carry no Hessian closure, so the Hessian is taken
# from a fitted object of the same model, data, weights and offset; mlt's
# closure evaluates at `parm` and does not depend on the fitted point.
evaluate <- function(fit, th, w, m0, d, off) {
  full <- tryCatch(suppressWarnings(mlt(m0, data = d, weights = w, offset = off)),
                   error = function(e) conditionMessage(e))
  list(
    logLik = as.numeric(logLik(fit, parm = th, w = w)),
    score_sum = tryCatch(colSums(estfun(fit, parm = th, w = w)),
                         error = function(e) conditionMessage(e)),
    hessian = if (is.character(full)) full else
      tryCatch(unname(as.matrix(Hessian(full, parm = th))),
               error = function(e) conditionMessage(e))
  )
}

inter_out <- list()
for (cs in inp$interaction) {
  res <- list(id = cs$id)
  r <- tryCatch({
    y <- num(cs$y); x <- num(cs$x); n <- length(y)
    Xs <- mat(cs$Xs); off <- num(cs$offset); w <- num(cs$weights)
    th <- num(cs$theta); p <- cs$p; q <- cs$q
    d <- data.frame(y = y)
    yv <- numeric_var("y", support = num(cs$y_support), bounds = c(-Inf, Inf))
    By <- Bernstein_basis(yv, order = cs$y_order, ui = "increasing")
    if (cs$xbasis == "bernstein") {
      d$x <- x
      Bx <- Bernstein_basis(numeric_var("x", support = c(0, 1)), order = cs$x_order)
    } else {
      d$x <- factor(x, levels = 0:(q - 1))
      Bx <- as.basis(~ x - 1, data = d)
    }
    Bs <- NULL
    if (!is.null(Xs)) {
      d$s1 <- Xs[, 1]
      Bs <- as.basis(~ s1, data = d, remove_intercept = TRUE)
    }
    m0 <- ctm(response = By, interacting = Bx, scaling = Bs,
              scale_shift = FALSE, todistr = cs$rdist)
    fit <- suppressWarnings(mlt(m0, data = d, weights = w, offset = off,
                                dofit = FALSE))
    cf <- coef(fit)
    stopifnot(length(cf) == length(th))
    # Python vec_C(Theta) is row-major on (p, q); R is y-fastest (column-major)
    Th <- matrix(th[seq_len(p * q)], p, q, byrow = TRUE)
    th_r <- c(as.vector(Th), th[-seq_len(p * q)])
    names(th_r) <- names(cf)
    coef(fit) <- th_r
    # map check: R's tensor design times the mapped Theta, scaled by
    # exp(0.5 s gamma), against the independent h (offset excluded).
    # (predict(type = "trafo") errors in mlt 1.8.4 for interacting + scaling.)
    MM <- model.matrix(b(bresponse = By, binteracting = Bx), data = d)
    h0 <- as.numeric(MM %*% th_r[seq_len(p * q)])
    if (!is.null(Xs)) h0 <- h0 * exp(0.5 * Xs[, 1] * th_r[p * q + 1])
    res$coef_names <- names(cf)
    res$trafo_exact <- h0
    res$perm <- c(as.vector(matrix(seq_len(p * q), p, q, byrow = TRUE)),
                  setdiff(seq_along(th), seq_len(p * q)))
    c(res, evaluate(fit, th_r, w, m0, d, off))
  }, error = function(e) { res$error <- conditionMessage(e); res })
  inter_out[[length(inter_out) + 1]] <- r
}

polr_out <- list()
for (cs in inp$polr) {
  res <- list(id = cs$id)
  r <- tryCatch({
    lev <- num(cs$level); K <- cs$K; n <- length(lev)
    X <- mat(cs$X); off <- num(cs$offset); w <- num(cs$weights)
    th <- num(cs$theta)
    d <- data.frame(y = factor(lev, levels = seq_len(K), ordered = TRUE),
                    x1 = X[, 1], x2 = X[, 2])
    m0 <- Polr(y ~ x1 + x2, data = d, method = cs$method, model_only = TRUE)
    fit <- suppressWarnings(mlt(m0, data = d, weights = w, offset = off,
                                dofit = FALSE))
    cf <- coef(fit)
    stopifnot(length(cf) == length(th))
    th_r <- c(th[seq_len(K - 1)], -th[-seq_len(K - 1)])
    names(th_r) <- names(cf)
    coef(fit) <- th_r
    # map check: trafo at levels 1..K-1 for the first rows equals
    # cut_k - x'beta_R (tram negative shift), offset excluded
    nd <- d[rep(1, K - 1), , drop = FALSE]
    nd$y <- factor(seq_len(K - 1), levels = seq_len(K), ordered = TRUE)
    tr <- as.numeric(predict(fit, newdata = nd, type = "trafo"))
    if (length(tr) > K - 1) tr <- diag(matrix(tr, K - 1))
    res$coef_names <- names(cf)
    res$trafo_row1 <- tr
    res$expected_trafo_row1 <- th[seq_len(K - 1)] +
      sum(X[1, ] * th[-seq_len(K - 1)])
    c(res, evaluate(fit, th_r, w, m0, d, off))
  }, error = function(e) { res$error <- conditionMessage(e); res })
  polr_out[[length(polr_out) + 1]] <- r
}

writeLines(toJSON(list(
  r_version = R.version.string,
  mlt = as.character(packageVersion("mlt")),
  tram = as.character(packageVersion("tram")),
  basefun = as.character(packageVersion("basefun")),
  variables = as.character(packageVersion("variables")),
  interaction = inter_out,
  polr = polr_out
), auto_unbox = TRUE, digits = NA), args[2])
