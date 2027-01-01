# R9: R fits of the designs with several of R's own settings. Usage: Rscript 10-r9-fit.R <dir> <tag>
# For every fit: coefficients, logLik, convergence code, seconds, R's own negative score.
suppressMessages({library(mlt); library(alabama)}); a <- commandArgs(TRUE); W <- a[1]; tag <- a[2]
T <- read.csv(file.path(W, "designs.csv")); v19 <- packageVersion("mlt") >= "1.9.0"; cat(tag, as.character(packageVersion("mlt")), "\n")
model <- function(t, d) { vy <- numeric_var("y", support = c(t$a, t$b), bounds = c(-Inf, Inf))
  By <- Bernstein_basis(vy, order = t$My, ui = "increasing")
  I <- if (is.na(t$Mx)) as.basis(~ x - 1, data = d) else Bernstein_basis(numeric_var("x", support = c(t$xa, t$xb)), order = t$Mx)
  ctm(By, interacting = I, sumconstr = FALSE, todistr = t$dist) }
# alabama::auglag with nothing changed except that the inner optim() codes are recorded
inner <- NULL; E <- new.env(parent = asNamespace("alabama"))
E$optim <- function(...) { r <- stats::optim(...); inner <<- c(inner, r$convergence); r }
for (f in c("auglag", "auglag1", "auglag2", "auglag3")) { g <- get(f, asNamespace("alabama")); environment(g) <- E; assign(f, g, E) }
al <- function(eps = 1e-7, itmax = 1000L, method = "BFGS", ...) { co <- list(...)
  list(auglag = function(theta, f, g, ui, ci, ...) { th <- theta; attributes(th) <- list(names = names(theta))
    E$auglag(par = th, fn = f, gr = g, hin = function(p) drop(ui %*% p - ci), hin.jac = function(p) as.matrix(ui),
      control.outer = list(kkt2.check = FALSE, eps = eps, itmax = itmax, method = method, trace = FALSE), control.optim = co)[c("par", "convergence", "value")] }) }
O <- if (v19) list(default = mltoptim(), activeset_nlminb = mltoptim()["activeset_nlminb"]) else list(
  default = mltoptim(),
  documented_maxit = mltoptim(auglag = list(kkt2.check = FALSE, eps = 1e-7, itmax = 1000L, method = "BFGS", maxit = 20000L))["auglag"],
  tight_abstol = mltoptim(abstol = 1e-12, reltol = 1e-14)["auglag"],
  eps_loose = mltoptim(auglag = list(kkt2.check = FALSE, eps = 1e-4, itmax = 1000L, method = "BFGS", maxit = 500L))["auglag"],
  recorded_as_default = al(), inner_maxit_500 = al(maxit = 500L), inner_maxit_20000 = al(maxit = 20000L),
  inner_maxit_reltol = al(maxit = 20000L, reltol = 1e-14), inner_reltol_only = al(reltol = 1e-14),
  auglag_nlminb = mltoptim(auglag = list(kkt2.check = FALSE, eps = 1e-7, itmax = 1000L, method = "nlminb"))["auglag"],
  auglag_nlminb_long = al(method = "nlminb", iter.max = 5000, eval.max = 10000),
  spg = mltoptim()["spg"], default_refit_from_own_point = mltoptim())
res <- cf <- NULL
for (i in seq_len(nrow(T))) { t <- T[i, ]; d <- read.csv(file.path(W, paste0(t$name, ".csv"))); d$y <- as.numeric(d$y); if (is.na(t$Mx)) d$x <- factor(d$x); M <- model(t, d)
  for (k in names(O)) { inner <- NULL; W0 <- NULL
    s <- system.time(m <- try(withCallingHandlers(mlt(M, data = d, optim = O[[k]], theta = if (k == "default_refit_from_own_point") th0), warning = function(w) { W0 <<- c(W0, conditionMessage(w)); invokeRestart("muffleWarning") }), silent = TRUE))["elapsed"]
    if (inherits(m, "try-error")) { cat(t$name, k, "ERROR", substr(m, 1, 90), "\n"); next }
    if (k == "default") th0 <- coef(m)
    p <- coef(m); sc <- Gradient(m)
    res <- rbind(res, data.frame(name = t$name, fit = paste0(tag, ":", k), ll = c(logLik(m)), conv = m$convergence, sec = s, inner1 = sum(inner == 1), inner = length(inner), warn = paste(substr(W0, 1, 40), collapse = ";")))
    cf <- rbind(cf, data.frame(name = t$name, fit = paste0(tag, ":", k), j = seq_along(p), theta = format(p, digits = 17), nscore = format(sc, digits = 17))) } }
write.csv(res, file.path(W, paste0("fits_", tag, ".csv")), row.names = FALSE); write.csv(cf, file.path(W, paste0("coef_", tag, ".csv")), row.names = FALSE, quote = FALSE)
print(res[c("name", "fit", "ll", "conv", "sec", "inner1", "inner", "warn")], digits = 9)
