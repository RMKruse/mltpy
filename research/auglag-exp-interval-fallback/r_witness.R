# R mlt on the #248 witness designs: interval-censored exponential, shift x.
# Usage: Rscript r_witness.R <dir> <tag> [<tag> ...]
suppressMessages({library(mlt); library(alabama); library(jsonlite)})
args <- commandArgs(TRUE)
dir <- args[1]
cat("R", format(getRversion()), "mlt", format(packageVersion("mlt")),
    "alabama", format(packageVersion("alabama")), "\n")

for (tag in args[-1]) {
  d <- read.csv(file.path(dir, paste0(tag, ".csv")))
  meta <- fromJSON(file.path(dir, paste0(tag, ".json")))
  n <- nrow(d); order <- as.integer(meta$job[2]); p <- order + 1
  d$yS <- survival::Surv(d$lo, d$hi, type = "interval2")
  yv <- numeric_var("yS", support = meta$support, bounds = c(0, Inf))
  m <- ctm(Bernstein_basis(yv, order = order, ui = "increasing"),
           shifting = ~ x1, data = d, todistr = "Exponential")
  F_of <- function(f) -as.numeric(logLik(f)) / n
  hlow <- function(th) th[1] + d$x1 * th[p + 1] + d$off
  cat(sprintf("\n=== %s  (trust-constr accepted F = %.9f)\n", tag, meta$tc_mean_nll))
  rep_fit <- function(label, f) {
    th <- coef(f)
    cat(sprintf("%-38s conv=%d F=%.9f gap=%+.3e min h(a|x)=% .2e\n", label,
                f$convergence, F_of(f), F_of(f) - meta$tc_mean_nll, min(hlow(th))))
  }
  start <- NULL
  trace(mlt:::.mlt_fit, tracer = quote(start <<- theta), print = FALSE)
  f_def <- mlt(m, data = d, offset = d$off)
  untrace(mlt:::.mlt_fit)
  cat("R start: theta_b[1..3] =", sprintf("%.4f", start[1:3]), "beta =",
      sprintf("%.4f", start[p + 1]), " min h(a|x) =", sprintf("%.3e", min(hlow(start))), "\n")
  rep_fit("mlt default mltoptim(), R start", f_def)
  rep_fit("auglag only, R start",
          mlt(m, data = d, offset = d$off, optim = mltoptim()["auglag"]))
  th_py <- c(seq(-d$off[1], -d$off[1] + 1, length.out = p), 0)
  rep_fit("auglag only, mltpy linear start",
          tryCatch(mlt(m, data = d, offset = d$off, theta = th_py,
                       optim = mltoptim()["auglag"]),
                   error = function(e) {cat("  error:", conditionMessage(e), "\n"); NULL}) %||% f_def)

  ## mltpy's support rule as explicit rows: R's own loglik/score + alabama::auglag.
  m0 <- mlt(m, data = d, offset = d$off, dofit = FALSE)
  w <- rep(1, n)
  nll <- function(th) -sum(m0$logliki(th, w))
  gr <- function(th) -colSums(m0$scorei(th, w))
  Dm <- diff(diag(p))
  hin <- function(th) c(Dm %*% th[1:p], hlow(th))
  jac <- function(th) rbind(cbind(Dm, 0), cbind(1, matrix(0, n, p - 1), d$x1))
  for (st in list(list("explicit support rows, mltpy start", th_py),
                  list("explicit support rows, R start", start))) {
    th0 <- st[[2]]
    if (any(hin(th0) < 0)) th0[1] <- th0[1] - min(hlow(th0)) + 1e-8
    r <- tryCatch(auglag(par = th0, fn = nll, gr = gr, hin = hin, hin.jac = jac,
                         control.outer = list(trace = FALSE, kkt2.check = FALSE)),
                  error = function(e) {cat("  error:", conditionMessage(e), "\n"); NULL})
    if (!is.null(r))
      cat(sprintf("%-38s conv=%d F=%.9f gap=%+.3e min h(a|x)=% .2e outer=%d\n", st[[1]],
                  r$convergence, r$value / n, r$value / n - meta$tc_mean_nll,
                  min(hlow(r$par)), r$outer.iterations))
  }
}
