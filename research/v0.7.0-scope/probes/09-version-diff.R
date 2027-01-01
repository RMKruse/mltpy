# Is anything mltpy uses as a reference different between the two versions?
#   Rscript 09-version-diff.R save <data dir> <out.rds>      (once per library)
#   Rscript 09-version-diff.R compare <old.rds> <new.rds>
# Saved per model: start value, coef, logLik, score, vcov, Hessian, residuals,
# and predictions. Compared with identical(), so a last-bit change shows.
a <- commandArgs(TRUE)
if (a[1] == "compare") {
  o <- readRDS(a[2]); n <- readRDS(a[3]); tot <- 0; bad <- character()
  for (m in names(o)) for (k in names(o[[m]])) { tot <- tot + 1
      # quantiles of censored fits carry the fitting call's environment; compare the values
    if (k == "quant" && is.list(o[[m]][[k]]) && identical(unname(lapply(unclass(o[[m]][[k]]), as.numeric)), unname(lapply(unclass(n[[m]][[k]]), as.numeric)))) next
    if (!identical(o[[m]][[k]], n[[m]][[k]])) bad <- c(bad, paste0(m, "$", k, ": ",
      tryCatch(format(max(abs(as.numeric(o[[m]][[k]]) - as.numeric(n[[m]][[k]])), na.rm = TRUE)), error = function(e) "shape"))) }
  cat(length(o), "models,", tot, "quantities compared with identical();", length(bad), "differ\n"); if (length(bad)) print(bad)
  err <- sum(vapply(unlist(o, recursive = FALSE), function(v) is.character(v) && startsWith(v[1], "ERROR"), NA)); cat("errors, the same in both:", err, "\n")
  quit()
}
here <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(here, "09-models.R")); suppressMessages(library(tram))
q <- function(e) suppressWarnings(tryCatch(e, error = function(e) paste("ERROR:", conditionMessage(e))))
take <- function(f, nd) list(start = f$theta, coef = coef(f), convergence = f$convergence, logLik = q(as.numeric(logLik(f))), df = q(attr(logLik(f), "df")),
  score = q(colSums(estfun(f))), vcov = q(vcov(f)), hessian = q(as.matrix(Hessian(f))), resid = q(residuals(f)),
  resid_scaling = q(residuals(f, what = "scaling")),
  trafo = q(predict(f, newdata = nd, type = "trafo", K = 20)), dens = q(predict(f, newdata = nd, type = "density", K = 20)),
  haz = q(predict(f, newdata = nd, type = "hazard", K = 20)), quant = q(predict(f, newdata = nd, type = "quantile", prob = c(.1, .5, .9), K = 50)),
  confband = q({set.seed(1); confband(f, newdata = nd[1, , drop = FALSE], K = 10, cheat = 20)}))
out <- list()
for (f in sort(list.files(a[2], pattern = "__0\\.json$"))) {
  if (startsWith(f, "x_n20000")) next
  s <- fromJSON(file.path(a[2], f)); b <- build(s)
  out[[f]] <- take(q(mlt(b$m, data = b$d)), b$d[1:3, setdiff(names(b$d), c("row", "y")), drop = FALSE])
}
data("GBSG2", package = "TH.data"); G <- GBSG2; G$y <- Surv(G$time, G$cens); G$tg <- G$tgrade
B <- MASS::Boston
tr <- list(
  coxph = quote(Coxph(y ~ horTh + age, data = G)), coxph_strata = quote(Coxph(y | horTh ~ age, data = G)),
  colr = quote(Colr(y ~ horTh, data = G)), survreg = quote(Survreg(y ~ horTh + age, data = G)),
  survreg_scale = quote(Survreg(y ~ horTh | horTh, data = G)), boxcox = quote(BoxCox(medv ~ lstat + rm, data = B)),
  boxcox_scale = quote(BoxCox(medv ~ lstat | rm, data = B)), lehmann = quote(Lehmann(medv ~ lstat, data = B)),
  lm = quote(Lm(medv ~ lstat + rm, data = B)), polr = quote(Polr(tg ~ age + horTh, data = G)))
for (k in names(tr)) { f <- eval(tr[[k]]); v <- setdiff(all.vars(tr[[k]][[2]]), c("y", "medv", "tg"))
  D <- eval(tr[[k]]$data)
  out[[k]] <- c(take(as.mlt(f), D[1:3, v, drop = FALSE]), list(perm = NULL, confint = q(confint(f)), summary = q(coef(summary(f))))) }
saveRDS(out, a[3])
cat("saved", length(out), "models with mlt", as.character(packageVersion("mlt")), "\n")
