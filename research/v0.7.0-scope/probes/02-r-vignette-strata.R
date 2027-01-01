# The strata models y | s ~ x of tram's vignette (tram.Rnw 403, 500, 801; the wine Polr
# models by MASS::housing, since package ordinal is not installed), exported for the
# prototype. Support is the data range: mltpy has no extrapolation beyond it.
# Usage: R_LIBS=<rlib> Rscript 02-r-vignette-strata.R <outdir>
suppressPackageStartupMessages({library(tram); library(survival); library(jsonlite)})
out <- commandArgs(TRUE)[1]; dir.create(out, showWarnings = FALSE)
data("BostonHousing2", package = "mlbench"); data("GBSG2", package = "TH.data")
data("housing", package = "MASS")
save1 <- function(tag, m, secs, y, ev, s, X, w, dist, negative, order, support) {
  mm <- as.mlt(m)
  write_json(list(case = tag, dist = dist, negative = negative, order = order, support = support,
                  ll = as.numeric(logLik(m)), theta = unname(coef(mm)), names = names(coef(mm)),
                  secs = secs, conv = mm$convergence), file.path(out, paste0(tag, ".json")),
             digits = NA, auto_unbox = TRUE)
  write.csv(cbind(data.frame(y = y, ev = ev, s = s, w = w), X), file.path(out, paste0(tag, ".csv")), row.names = FALSE)
  cat(sprintf("%-22s n %4d npar %3d logLik %.6f conv %s  %.1fs\n", tag, length(y), length(coef(mm)), logLik(m), mm$convergence, secs)) }
B <- BostonHousing2; B$y <- with(B, Surv(cmedv, cmedv < 50))
fB <- ~ crim + zn + indus + nox + rm + age + dis + rad + tax + ptratio + b + lstat
f <- y | 0 + chas ~ crim + zn + indus + nox + rm + age + dis + rad + tax + ptratio + b + lstat
X <- model.matrix(fB, B)[, -1]
for (k in c("BoxCox", "Colr")) {
  t <- system.time(m <- get(k)(f, data = B, support = c(5, 50), bounds = c(0, Inf), order = 6))[3]
  save1(paste0(k, "_BH"), m, t, B$cmedv, B$cmedv < 50, as.integer(B$chas) - 1, X, 1,
        c(BoxCox = "normal", Colr = "logistic")[[k]], k == "BoxCox", 6, c(5, 50)) }
G <- GBSG2; G$time <- as.numeric(G$time); G$y <- with(G, Surv(time, cens)); su <- range(G$time)
t <- system.time(m <- Coxph(y | 0 + horTh ~ 1, data = G, support = su, bounds = c(0, Inf), order = 6))[3]
save1("Coxph_GBSG2", m, t, G$time, G$cens == 1, as.integer(G$horTh) - 1, matrix(0, nrow(G), 0), 1, "min_extreme_value", FALSE, 6, su)
t <- system.time(m <- Coxph(y | 0 + horTh ~ age + pnodes, data = G, support = su, bounds = c(0, Inf), order = 6))[3]
save1("Coxph_GBSG2_shift", m, t, G$time, G$cens == 1, as.integer(G$horTh) - 1, as.matrix(G[c("age", "pnodes")]), 1, "min_extreme_value", FALSE, 6, su)
H <- housing[housing$Freq > 0, ]
for (k in c("logistic", "probit")) {
  t <- system.time(m <- Polr(Sat | 0 + Infl ~ Type + Cont, data = H, weights = H$Freq, method = k))[3]
  save1(paste0("Polr_", k), m, t, as.integer(H$Sat), TRUE, as.integer(H$Infl) - 1,
        model.matrix(~ Type + Cont, H)[, -1], H$Freq, c(logistic = "logistic", probit = "normal")[[k]], TRUE, 0, c(1, 2)) }
