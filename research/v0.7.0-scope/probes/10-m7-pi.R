# M7: PI between two profiles of an interaction model, R side. Usage: Rscript 10-m7-pi.R <dir>
suppressMessages(library(tram)); W <- commandArgs(TRUE)[1]; set.seed(77); n <- 300
d <- data.frame(g = factor(rep(0:1, n / 2)), x = runif(n)); d$y <- ifelse(d$g == "1", 1 + 1.7 * rlogis(n), rlogis(n)) + d$x
sup <- range(d$y) + c(-.5, .5)
M <- list(oh = Colr(y | 0 + g ~ 1, data = d, order = 5, support = sup, bounds = c(-Inf, Inf)), lin = BoxCox(y | x ~ 1, data = d, order = 5, support = sup, bounds = c(-Inf, Inf)))
out <- NULL
for (k in names(M)) { m <- as.mlt(M[[k]]); r <- d[1, ]; s <- d[1, ]; if (k == "oh") { r$g[] <- "0"; s$g[] <- "1" } else { r$x <- .1; s$x <- .9 }
  f <- function(y) c(predict(m, newdata = r, q = y, type = "distribution")) * c(predict(m, newdata = s, q = y, type = "density"))
  I <- function(a, b) integrate(f, a, b, rel.tol = 1e-11, subdivisions = 2000)$value
  L <- diff(sup); pi_all <- I(sup[1] - 3 * L, sup[1]) + I(sup[1], sup[2]) + I(sup[2], sup[2] + 3 * L); pi_sup <- I(sup[1], sup[2])
  cat(sprintf("%s: PI over the extrapolated line %.12f, over the support only %.12f, logLik %.8f conv %d\n", k, pi_all, pi_sup, logLik(m), m$convergence)); print(coef(m))
  out <- rbind(out, data.frame(model = k, j = seq_along(coef(m)), theta = format(coef(m), digits = 17), pi = format(pi_all, digits = 15), pis = format(pi_sup, digits = 15), ll = format(c(logLik(m)), digits = 15))) }
write.csv(out, file.path(W, "m7_coef.csv"), row.names = FALSE, quote = FALSE); d$y <- format(d$y, digits = 17); d$x <- format(d$x, digits = 17); write.csv(d, file.path(W, "m7_data.csv"), row.names = FALSE, quote = FALSE); writeLines(format(sup, digits = 17), file.path(W, "m7_sup.txt"))
