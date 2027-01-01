# Probe 08-02: R references for the prototypes in 08-03 and 08-04.
# Usage: Rscript 08-02-r-reference.R <out-dir>
suppressPackageStartupMessages({library(mlt); library(tram); library(multcomp); library(survival)})
out <- commandArgs(TRUE)[1]; dir.create(out, showWarnings = FALSE, recursive = TRUE)
ref <- "/Users/entropy/Git/mltpy/reference"
w <- function(x, f) write.table(format(x, digits = 17), file.path(out, f), row.names = FALSE,
                                col.names = FALSE, quote = FALSE)
cat("mlt", as.character(packageVersion("mlt")), "tram", as.character(packageVersion("tram")), "\n")

## --- (a), (b), (c): bs x bs, exact, normal and logistic, repo fixture data -------------
y <- scan(file.path(ref, "interaction_bs_bs_y_train.txt"), quiet = TRUE)
x <- scan(file.path(ref, "interaction_bs_bs_x_train.txt"), quiet = TRUE)
ab <- scan(file.path(ref, "interaction_bs_bs_y_support.txt"), quiet = TRUE)
vy <- numeric_var("y", support = ab); vx <- numeric_var("x", support = c(0, 1))
for (d in c("Normal", "Logistic", "MinExtrVal")) {
  m <- mlt(ctm(Bernstein_basis(vy, order = 2, ui = "increasing"),
               interacting = Bernstein_basis(vx, order = 2), todistr = d),
           data = data.frame(y = y, x = x))
  w(coef(m), paste0("bsbs_", d, "_theta.txt"))
  w(residuals(m), paste0("bsbs_", d, "_res_shift.txt"))
  w(residuals(m, what = "scaling"), paste0("bsbs_", d, "_res_scale.txt"))
  set.seed(1)
  for (ty in c("trafo", "distribution", "survivor", "cumhazard")) {
    cb <- confband(m, newdata = data.frame(x = 0.4), type = ty, K = 20,
                   calpha = univariate_calpha())
    w(cb, paste0("bsbs_", d, "_band_pw_", ty, ".txt"))
  }
  cb <- confband(m, newdata = data.frame(x = 0.4), type = "trafo", K = 20)
  w(cb, paste0("bsbs_", d, "_band_sim_trafo.txt"))
  cat(d, "logLik", format(logLik(m), digits = 12), "sim calpha", attr(cb, "calpha"), "\n")
}

## --- (d), (e), (i): stratified Cox, right-censored, with and without shift, truncated -----
set.seed(7)
n <- 400
s <- factor(sample(0:1, n, TRUE)); z <- rnorm(n); u <- rnorm(n)
t0 <- rexp(n, exp(-0.3 * z))^(ifelse(s == "1", 0.6, 1.2)) * 2
cc <- runif(n, 0.5, 6); time <- pmin(t0, cc); ev <- as.numeric(t0 <= cc)
sup <- c(0, max(time) + 0.1)
d <- data.frame(time = time, ev = ev, s = s, z = z, u = u); d$S <- Surv(d$time, d$ev)
write.csv(data.frame(time, ev, s = as.numeric(as.character(s)), z, u), file.path(out, "cox.csv"), row.names = FALSE)
w(sup, "cox_support.txt")
vt <- numeric_var("S", support = sup, bounds = c(0, Inf))
B <- Bernstein_basis(vt, order = 4, ui = "increasing"); I <- as.basis(~ s - 1, data = d)
one <- function(m, lab) {
  w(coef(m), paste0(lab, "_theta.txt")); w(residuals(m), paste0(lab, "_res.txt"))
  w(sandwich::estfun(m), paste0(lab, "_estfun.txt")); w(as.numeric(logLik(m)), paste0(lab, "_ll.txt"))
  D <- diff(matrix(coef(m)[1:10], 5)); cat("  min monotone step", format(min(D)), "\n")
  cat(lab, "conv", m$convergence, "ll", format(as.numeric(logLik(m)), digits = 12), "names", names(coef(m)), "\n")
}
one(mlt(ctm(B, interacting = I, todistr = "MinExtrVal"), data = d), "strat")
one(mlt(ctm(B, interacting = I, shifting = ~ z, data = d, todistr = "MinExtrVal"), data = d), "stratshift")
one(suppressWarnings(mlt(ctm(B, interacting = I, scaling = ~ u, data = d, todistr = "MinExtrVal"), data = d)), "stratscale")
one(suppressWarnings(mlt(ctm(B, interacting = I, shifting = ~ z, scaling = ~ u, data = d, todistr = "MinExtrVal"), data = d)), "stratshiftscale")
## interval censored
set.seed(9)
lo <- floor(time * 2) / 2; hi <- pmin(lo + 0.5, sup[2])
write.csv(data.frame(lo, hi), file.path(out, "int.csv"), row.names = FALSE)
d$S <- Surv(lo, hi, type = "interval2")
one(mlt(ctm(B, interacting = I, todistr = "MinExtrVal"), data = d), "stratint")
## left truncated + right censored
set.seed(11)
e <- ifelse(runif(n) < 0.5, 0, runif(n, 0, 0.6) * time)  # half enter at time 0
write.csv(data.frame(e), file.path(out, "trunc.csv"), row.names = FALSE)
d$S <- Surv(e, time, ev)
one(mlt(ctm(B, interacting = I, todistr = "MinExtrVal"), data = d), "strattrunc")
