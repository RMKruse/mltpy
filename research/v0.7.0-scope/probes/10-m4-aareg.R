# M4: Aareg with one covariate, exact data: R side. Usage: Rscript 10-m4-aareg.R <dir>
suppressMessages(library(tram)); W <- commandArgs(TRUE)[1]; set.seed(31); n <- 400
x <- runif(n, 1, 3); g <- factor(rep(0:1, n / 2)); u <- rexp(n)
inv <- function(a, b) (-a + sqrt(a^2 + 4 * b * u)) / (2 * b)     # H(t|x) = a t + b t^2
d <- data.frame(x = x, g = g); d$t <- inv(.2 + .3 * x, .1); d$s <- inv(.5 + .5 * (g == "1"), .3)
b <- c(0, 1.02 * max(d$t)); b2 <- c(0, 1.02 * max(d$s)); cat("supports", format(b, digits = 17), format(b2, digits = 17), "\n")
m1 <- Aareg(t | x ~ 1, data = d, order = 4, support = b); m2 <- Aareg(s | 0 + g ~ 1, data = d, order = 4, support = b2)
q <- seq(.1, .9, .1) * b[2]
for (m in list(m1, m2)) { mm <- as.mlt(m); print(round(coef(mm), 6)); cat(sprintf("logLik %.9f df %d conv %d base %s\n", logLik(mm), as.integer(attr(logLik(mm), "df")), mm$convergence, mm$model$todistr$name)) }
Hz <- sapply(c(1.2, 2, 2.8), function(v) predict(as.mlt(m1), newdata = data.frame(x = v), q = q, type = "cumhazard"))
write.csv(d, file.path(W, "m4_data.csv"), row.names = FALSE); write.csv(data.frame(q = q, Hz), file.path(W, "m4_H.csv"), row.names = FALSE)
write.csv(data.frame(a = b, b = b2), file.path(W, "m4_sup.csv"), row.names = FALSE)
writeLines(format(c(logLik(as.mlt(m1)), logLik(as.mlt(m2))), digits = 15), file.path(W, "m4_ll.txt"))
writeLines(format(c(coef(as.mlt(m1)), coef(as.mlt(m2))), digits = 17), file.path(W, "m4_coef.txt"))
