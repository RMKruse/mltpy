# R mlt on the witness features_27_s1 (#224).
#
# Usage: Rscript research/truncated-search-default/r_witness.R <witness.csv>
# (the CSV comes from export_case.py). Normal link, Bernstein order 4 on (0, 1),
# exact responses truncated to (0.01, 0.99), constant offset; h enters with the
# offset's positive sign in both mlt and mltpy. F = -logLik / n.
suppressMessages(library(mlt))
args <- commandArgs(TRUE)
d <- read.csv(args[1])
n <- nrow(d)
d$yR <- R(d$y, tleft = d$tl, tright = d$tu)
m <- ctm(Bernstein_basis(numeric_var("yR", support = c(0, 1)), order = 4,
                         ui = "increasing"), todistr = "Normal")
cat("mlt", format(packageVersion("mlt")), "alabama", format(packageVersion("alabama")), "\n")

report <- function(label, f) {
  cat(sprintf("%-34s convergence=%d F=%.9f coef=%s\n", label, f$convergence,
              -as.numeric(logLik(f)) / n, paste(sprintf("%.9f", coef(f)), collapse = ",")))
}

# The start mlt() hands to its optimisers (mlt:::.mlt_start).
start <- NULL
trace(mlt:::.mlt_fit, tracer = quote(start <<- theta), print = FALSE)
fit_default <- mlt(m, data = d, offset = d$off)
untrace(mlt:::.mlt_fit)
cat("R start:", sprintf("%.12f", start), "\n")

report("default mltoptim(), R start", fit_default)
report("auglag only, R start", mlt(m, data = d, offset = d$off, optim = mltoptim()["auglag"]))
report("spg only, R start", mlt(m, data = d, offset = d$off, optim = mltoptim()["spg"]))
# mltpy's package start: linspace(0, 1, 5).
report("auglag only, mltpy package start",
       mlt(m, data = d, offset = d$off, theta = seq(0, 1, length.out = 5),
           optim = mltoptim()["auglag"]))
