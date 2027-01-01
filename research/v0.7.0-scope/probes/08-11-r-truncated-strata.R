# Probe 08-11 (R side): left-truncated strata where some rows are not truncated at all (tleft = -Inf). Arg: ref dir
suppressPackageStartupMessages(library(mlt)); ref <- commandArgs(TRUE)[1]
d <- read.csv(file.path(ref, "cox.csv")); e <- read.csv(file.path(ref, "trunc.csv"))$e
d$s <- factor(d$s); sup <- scan(file.path(ref, "cox_support.txt"), quiet = TRUE); e[e == 0] <- -Inf
vt <- numeric_var("S", support = sup, bounds = c(0, Inf)); B <- Bernstein_basis(vt, order = 4, ui = "increasing")
d$S <- R(object = ifelse(d$ev == 1, d$time, NA), cleft = ifelse(d$ev == 0, d$time, NA), cright = ifelse(d$ev == 0, Inf, NA), tleft = e)
m <- mlt(ctm(B, interacting = as.basis(~ s - 1, data = d), todistr = "MinExtrVal"), data = d)
cat("conv", m$convergence, "ll", format(as.numeric(logLik(m)), digits = 13), "\n"); print(matrix(coef(m), 5))
write(format(as.numeric(coef(m)), digits = 17), file.path(ref, "strattrunc2_theta.txt"), ncolumns = 1)
write(format(as.numeric(logLik(m)), digits = 15), file.path(ref, "strattrunc2_ll.txt"))
