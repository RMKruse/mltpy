# R: fixed coefficients and profile intervals on interacting models; the exponential
# base; an empty stratum; x-bases that are no partition of unity.
# Usage: Rscript 02-r-fixed-profile.R <outdir of 02-r-interaction-likelihoods.R> <part>
suppressPackageStartupMessages({library(mlt); library(tram); library(survival)})
a <- commandArgs(TRUE); part <- a[2]
rd <- function(case) { d <- read.csv(file.path(a[1], paste0(case, ".csv")))
  d$s <- factor(d$s, levels = 0:2, labels = c("a", "b", "c"))
  e <- !is.na(d$exact)
  d$y <- R(ifelse(e, d$exact, NA), cleft = ifelse(e, NA, d$lower), cright = ifelse(e, NA, d$upper)); d }
B <- Bernstein_basis(numeric_var("y", support = c(0, 10), bounds = c(-Inf, Inf)), order = 5, ui = "increasing")
Bs <- function(d) as.basis(~ 0 + s, data = d)
say <- function(tag, expr) { w <- character()
  r <- tryCatch(withCallingHandlers(expr, warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }),
                error = function(e) paste("ERROR", conditionMessage(e)))
  cat(sprintf("%-34s %s%s\n", tag, paste(format(r, digits = 10), collapse = " "),
              if (length(w)) paste0("  | warnings: ", paste(unique(substr(w, 1, 90)), collapse = "; ")) else "")); invisible(r) }
info <- function(m) c(ll = as.numeric(logLik(m)), df = attr(logLik(m), "df"), conv = m$convergence)
if (part == "fixed") {
  d <- rd("right_mev")
  m0 <- ctm(B, interacting = Bs(d), shifting = ~ x, data = d, todistr = "MinExtrVal")
  f <- mlt(m0, data = d); nm <- names(coef(f)); cat("names:", nm, "\n")
  say("free", info(f))
  say("fixed first of stratum a", info(g <- mlt(m0, data = d, fixed = c("Bs1(y):sa" = -4))))
  say("  its coef / vcov dims", c(coef(g)[1:3], dim(vcov(g))))
  say("fixed interior of stratum b", info(mlt(m0, data = d, fixed = c("Bs3(y):sb" = 0.2))))
  say("fixed shift x = 0", info(mlt(m0, data = d, fixed = c("x" = 0))))
  ms <- ctm(B, interacting = Bs(d), scaling = ~ z, data = d, todistr = "MinExtrVal")
  say("fixed scale term", info(mlt(ms, data = d, fixed = c("scl_z" = 0))))
  d$S <- with(d, Surv(lower, !is.na(exact)))
  d$S <- with(d, Surv(ifelse(is.na(exact), lower, exact), !is.na(exact)))
  C <- Coxph(S | s ~ x, data = d, support = c(0, 10), bounds = c(-Inf, Inf), order = 5)
  say("Coxph(S | s ~ x)", c(logLik(C), coef(C)))
  say("  Wald ci", confint(C)); say("  profile ci", confint(profile(C)))
}
if (part == "exponential") {
  for (k in c("exact_normal", "right_mev")) { d <- rd(k)
    for (sc in c(FALSE, TRUE)) {
      m <- if (sc) ctm(B, interacting = Bs(d), scaling = ~ z, data = d, todistr = "Exponential")
           else ctm(B, interacting = Bs(d), data = d, todistr = "Exponential")
      f <- NULL; say(paste(k, "exponential scale", sc), info(f <- mlt(m, data = d)))
      if (!is.null(f)) say("  min h(support[1])", min(coef(f)[c(1, 7, 13)])) } }
  d <- rd("right_mev"); d$S <- with(d, Surv(ifelse(is.na(exact), lower, exact), !is.na(exact)))
  say("Aareg(S | s ~ 1)", { g <- Aareg(S | s ~ 1, data = d, support = c(0, 10), bounds = c(0, Inf), order = 5)
    c(logLik(g), g$convergence, range(coef(as.mlt(g)))) })
}
if (part == "empty") {
  d <- rd("right_mev"); d2 <- d[d$s != "c", ]
  m0 <- ctm(B, interacting = Bs(d), todistr = "MinExtrVal")
  say("two of three levels observed", info(f <- mlt(m0, data = d2))); print(round(coef(f), 3))
  say("  vcov diag", diag(vcov(f)))
  d3 <- rbind(d2, d[which(d$s == "c")[1], ])
  say("one row in stratum c", info(f <- mlt(m0, data = d3))); print(round(coef(f)[13:18], 3))
  say("  vcov diag c", diag(vcov(f))[13:18])
  d4 <- d; i <- which(d4$s == "c"); d4 <- rbind(d2, d[i[is.na(d$exact[i])], ])
  say("stratum c all right-censored", info(f <- mlt(m0, data = d4))); print(round(coef(f)[13:18], 3))
  say("  vcov diag c", diag(vcov(f))[13:18])
}
if (part == "xbasis") {
  d <- rd("exact_normal"); set.seed(1); d$w <- runif(nrow(d))
  try1 <- function(tag, bx, sum) { m <- ctm(B, interacting = bx, sumconstr = sum, todistr = "Normal")
    f <- NULL; say(tag, info(f <- mlt(m, data = d)))
    if (is.null(f)) return(invisible())
    g <- expand.grid(u = seq(0, 1, length = 41), w = c(0, .5, 1), y = seq(0, 10, length = 41))
    X <- model.matrix(f$model$model, data = g, deriv = c(y = 1))
    say("   min h'(y|x) on the x box", min(X %*% coef(f))) }
  try1("~ u        (1,u) corners", as.basis(~ u, data = d, scale = TRUE), TRUE)
  try1("Bernstein(u, 1)", Bernstein_basis(numeric_var("u", support = range(d$u)), order = 1), FALSE)
  try1("~ u + w    additive, corners", as.basis(~ u + w, data = d, scale = TRUE), TRUE)
  try1("~ u + w    column-wise", as.basis(~ u + w, data = d, scale = TRUE), FALSE)
  try1("~ u + u^2  corners", as.basis(~ u + I(u^2), data = d, scale = TRUE), TRUE)
  d$v <- 2 * d$u - 1
  try1("~ u - .5 scale=FALSE column-wise", as.basis(~ I(u - .5), data = d), FALSE)
  try1("Legendre(u, 2) column-wise", Legendre_basis(numeric_var("u", support = c(0, 1)), order = 2), FALSE)
}
