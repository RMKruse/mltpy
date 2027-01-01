## Probe 03-roc: ROC of the interacting model y | 0 + trt ~ 1 from R's predict(),
## profile A as reference; and which probability PI(newdata, reference) returns.
## Run: R_LIBS=<rlib> Rscript 03-roc.R <refdir of 03-reference.R>
suppressPackageStartupMessages(library("tram"))
out <- commandArgs(TRUE)[1]; z <- read.csv(file.path(out, "data.csv"))
sup <- as.numeric(readLines(file.path(out, "support.txt")))
d <- data.frame(y = z$y, trt = factor(z$trt, 0:1, c("A", "B")))
q <- as.mlt(Colr(y | 0 + trt ~ 1, data = d, order = 6, support = sup, bounds = c(-Inf, Inf),
                 optim = mltoptim(abstol = 1e-14, reltol = 1e-14)))
n <- function(k) data.frame(trt = factor(k, c("A", "B")))
F <- function(y, k) c(predict(q, newdata = n(k), q = y, type = "distribution"))
p <- 1:9 / 10
roc <- sapply(p, function(p) 1 - F(uniroot(function(y) F(y, "A") - (1 - p), sup, tol = 1e-13)$root, "B"))
write.csv(data.frame(p = p, roc = format(roc, digits = 17)), file.path(out, "roc.csv"),
          row.names = FALSE, quote = FALSE)
m <- Colr(y ~ trt, data = d, order = 6, support = sup)
A <- d$y[d$trt == "A"]; B <- d$y[d$trt == "B"]
cat("PI(newdata = B, reference = A):", PI(m, newdata = n("B"), reference = n("A")),
    "| empirical P(A <= B):", mean(outer(A, B, "<=")), " P(B <= A):", mean(outer(B, A, "<=")), "\n")
