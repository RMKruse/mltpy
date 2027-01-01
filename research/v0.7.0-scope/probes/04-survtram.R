## Probe 04-survtram (R side): the survtram tutorial's model types on simulated data with
## the tutorial's mix of exact, interval- and right-censored rows.
suppressPackageStartupMessages({library("tram"); library("survival"); library("nlme")})
out <- commandArgs(TRUE)[1]
set.seed(29); n <- 300
arm <- rep(0:1, length.out = n); age <- round(rnorm(n, 60, 9)); st <- rbinom(n, 1, .5)
t <- rweibull(n, 1.3, 10 * exp(.35 * arm - .01 * (age - 60) + .3 * st))
ce <- runif(n, 3, 25); vis <- function(x) 2 * x
lo <- hi <- t; ic <- rbinom(n, 1, .5) == 1
lo[ic] <- pmax(floor(t[ic] / 2) * 2, .01); hi[ic] <- floor(t[ic] / 2) * 2 + 2
rc <- t > ce; lo[rc] <- ce[rc]; hi[rc] <- Inf
d <- data.frame(lo, hi, arm = factor(arm), age, st = factor(st))
d$y <- with(d, Surv(lo, hi, type = "interval2"))
write.csv(data.frame(lo, hi = ifelse(is.finite(hi), hi, 1e9), arm, age, st),
          file.path(out, "surv.csv"), row.names = FALSE)
su <- c(.01, max(lo, hi[is.finite(hi)])); b <- c(0, Inf)
cat("exact", sum(lo == hi), " interval", sum(lo < hi & is.finite(hi)), " right",
    sum(!is.finite(hi)), " support", su, "\n")
f <- list(
    weibull = Survreg(y ~ arm, data = d, dist = "weibull"),
    cox = Coxph(y ~ arm, data = d, support = su, bounds = b),
    cox_scale = Coxph(y ~ arm | arm, data = d, support = su, bounds = b),
    colr = Colr(y ~ arm, data = d, support = su, bounds = b),
    cox_strata = Coxph(y | st ~ arm, data = d, support = su, bounds = b),
    cox_timevar = Coxph(y | arm ~ 1, data = d, support = su, bounds = b),
    cox_timevar_age = Coxph(y | arm ~ age, data = d, support = su, bounds = b))
r <- data.frame(model = names(f), ll = sapply(f, function(m) c(logLik(m))),
                coef = sapply(f, function(m) if (length(coef(m))) coef(m)[1] else NA))
print(r, digits = 10, row.names = FALSE)
write.csv(r, file.path(out, "surv_ref.csv"), row.names = FALSE, quote = FALSE)
## mtram takes an interacting margin
o <- as.data.frame(nlme::Orthodont); o$Subject <- factor(as.character(o$Subject))
m <- BoxCox(distance | Sex ~ age, data = o)
mm <- mtram(m, ~ (1 | Subject), data = o)
cat("mtram on y | Sex ~ age: logLik", c(logLik(mm)), " conv", mm$convergence,
    " npar", length(coef(mm)), "\n")
