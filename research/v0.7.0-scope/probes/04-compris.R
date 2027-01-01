## Probe 04-compris: Compris = Mmlt with one censored margin per competing event.
## Which part of the likelihood is Monte Carlo, and is it exact for two events?
suppressPackageStartupMessages({library("tram"); library("survival"); library("mvtnorm")})
set.seed(29)
n <- 200
x <- rnorm(n)
L <- chol(matrix(c(1, .5, .5, 1), 2))
Z <- matrix(rnorm(2 * n), n) %*% L
t1 <- qweibull(pnorm(Z[, 1]), 1.5, exp(-.5 * x)); t2 <- qweibull(pnorm(Z[, 2]), 1.2, 1.5)
ce <- runif(n, .5, 2.5)
tm <- pmin(t1, t2, ce)
st <- factor(ifelse(tm == t1, "relapse", ifelse(tm == t2, "death", "admin_cens")),
             levels = c("admin_cens", "relapse", "death"))
d <- data.frame(y = Surv(tm, st), x = x)
print(table(st))
fit <- function(seed, M = 1000) Compris(y ~ x, data = d, args = list(seed = seed,
                                        type = "MC", M = M))
s <- system.time(m1 <- fit(1)); m2 <- fit(2)
cat("seconds per fit", s[["elapsed"]], " npar", length(coef(m1)), "\n")
cat("class", class(m1), "\n")
cat("logLik seed 1", c(logLik(m1)), " seed 2", c(logLik(m2)), "\n")
cat("coef x:  seed 1", coef(m1)["Event_relapse.x"], coef(m1)[grep("[.]x$", names(coef(m1)))], "\n")
cat("coef lambda: seed 1", tail(coef(m1), 1), " seed 2", tail(coef(m2), 1), "\n")
## the log-likelihood at the same parameters, bivariate normal evaluated exactly
mg <- lapply(m1$models$models, function(m) m)
th <- coef(m1); lam <- tail(th, 1); nm <- names(mg)
Om <- matrix(c(1, lam, 0, 1), 2); D <- sqrt(diag(solve(Om) %*% t(solve(Om))))
S <- solve(Om) %*% t(solve(Om)); S <- S / tcrossprod(D)
ll <- 0; ex <- cbind(st == "relapse", st == "death"); z <- zp <- matrix(0, n, 2)
for (j in 1:2) {
    mj <- as.mlt(mg[[j]]); cf <- coef(mj)
    v <- th[startsWith(names(th), nm[j])][seq_along(cf)]; cf[] <- v; coef(mj) <- cf
    nd <- data.frame(tm, x); names(nd)[1] <- nm[j]
    X <- model.matrix(mj$model, data = nd); drv <- setNames(1, nm[j])
    h <- c(X %*% cf); hp <- c(model.matrix(mj$model, data = nd, deriv = drv) %*% cf)
    p <- mj$todistr$p; dd <- mj$todistr$d
    z[, j] <- qnorm(p(h, log.p = TRUE), log.p = TRUE)
    zp[, j] <- log(dd(h)) + log(hp) - dnorm(z[, j], log = TRUE)
}
r <- S[1, 2]; co <- !ex[, 1] & !ex[, 2]
l <- numeric(n)
for (j in 1:2) { k <- 3 - j; i <- ex[, j]
    l[i] <- dnorm(z[i, j], log = TRUE) + zp[i, j] +
        pnorm((z[i, k] - r * z[i, j]) / sqrt(1 - r^2), lower.tail = FALSE, log.p = TRUE) }
l[co] <- sapply(which(co), function(i) log(pmvnorm(z[i, ], c(Inf, Inf), corr = S,
                                                   algorithm = TVPACK())))
cat("exact bivariate normal logLik at the seed-1 estimate", sum(l),
    " MC minus exact", c(logLik(m1)) - sum(l), "\n")
cat("rows needing a 2-d integral:", sum(co), "of", n, "\n")
