# M6: reference critical values from mvtnorm for three correlation matrices written by 10-m6-calpha.py.
suppressMessages(library(mvtnorm)); W <- commandArgs(TRUE)[1]; cat("mvtnorm", as.character(packageVersion("mvtnorm")), "\n")
for (k in c("rank4", "near", "rank2")) { C <- as.matrix(read.csv(file.path(W, paste0("m6_", k, ".csv")), header = FALSE)); dimnames(C) <- NULL; K <- nrow(C)
  C <- (C + t(C)) / 2; diag(C) <- 1
  p <- function(c, seed) { set.seed(seed); r <- pmvnorm(rep(-c, K), rep(c, K), corr = C, algorithm = GenzBretz(maxpts = 2e6, abseps = 1e-7, releps = 0)); c(r, attr(r, "error")) }
  d <- sapply(1:6, function(s) { set.seed(s); qmvt(.95, df = 0, corr = C, tail = "both.tails")$quantile })
  t <- system.time(h <- sapply(1:3, function(s) uniroot(function(c) p(c, s)[1] - .95, c(1.9, 3.5), tol = 1e-7)$root))["elapsed"]
  cat(sprintf("%-6s K %d: qmvt default mean %.5f sd %.1e | tight (2e6 points) %s | error bound of the cdf %.1e | %.0f s\n", k, K, mean(d), sd(d), paste(sprintf("%.5f", h), collapse = " "), p(mean(h), 9)[2], t)) }
