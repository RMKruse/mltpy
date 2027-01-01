# Probe 08-06 (R side): a pinned bs x bs fit and tram's score_test. Usage: Rscript ... <ref-dir>
suppressPackageStartupMessages({library(mlt); library(tram); library(survival)})
out <- commandArgs(TRUE)[1]; ref <- "/Users/entropy/Git/mltpy/reference"
y <- scan(file.path(ref, "interaction_bs_bs_y_train.txt"), quiet = TRUE)
x <- scan(file.path(ref, "interaction_bs_bs_x_train.txt"), quiet = TRUE)
ab <- scan(file.path(ref, "interaction_bs_bs_y_support.txt"), quiet = TRUE)
vy <- numeric_var("y", support = ab); vx <- numeric_var("x", support = c(0, 1))
m0 <- ctm(Bernstein_basis(vy, order = 2, ui = "increasing"), interacting = Bernstein_basis(vx, order = 2), todistr = "Normal")
d <- data.frame(y = y, x = x)
pins <- list(c("Bs2(y):Bs1(x)" = 0.5), c("Bs1(y):Bs3(x)" = -4), c("Bs2(y):Bs1(x)" = 0.5, "Bs3(y):Bs2(x)" = 2))
print(names(coef(mlt(m0, data = d))))
for (p in pins) { f <- mlt(m0, data = d, fixed = p); cat("PIN", paste(names(p), p), "ll", format(as.numeric(logLik(f)), digits = 15), "\n") }
cx <- read.csv(file.path(out, "cox.csv")); cx$S <- Surv(cx$time, cx$ev); cx$s <- factor(cx$s)
sup <- scan(file.path(out, "cox_support.txt"), quiet = TRUE)
f1 <- Coxph(S ~ z, data = cx, support = sup, bounds = c(0, Inf), order = 4)
st <- score_test(f1, "z"); cat("SCORE shift z:", format(st$statistic, digits = 12), "ci", format(st$conf.int, digits = 8), "\n")
f2 <- Coxph(S | s ~ z, data = cx, support = sup, bounds = c(0, Inf), order = 4)
st <- score_test(f2, "z"); cat("SCORE strata z:", format(st$statistic, digits = 12), "ci", format(st$conf.int, digits = 8), "\n")
