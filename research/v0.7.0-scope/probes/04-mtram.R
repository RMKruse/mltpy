## Probe 04-mtram (R side): marginally interpretable models for clustered data.
suppressPackageStartupMessages({library("tram"); library("nlme")})
out <- commandArgs(TRUE)[1]
d <- as.data.frame(nlme::Orthodont); d$Subject <- factor(as.character(d$Subject))
write.csv(data.frame(y = d$distance, age = d$age, id = as.integer(d$Subject)),
          file.path(out, "ortho.csv"), row.names = FALSE)
su <- range(d$distance); res <- NULL
for (nm in c("BoxCox", "Colr")) {
    m <- get(nm)(distance ~ age, data = d, support = su, bounds = su)
    s <- system.time(mm <- mtram(m, ~ (1 | Subject), data = d))
    cat(nm, " marginal model logLik", c(logLik(m)), " mtram logLik",
        format(c(logLik(mm)), digits = 12), " conv", mm$convergence,
        " seconds", s[["elapsed"]], "\n"); print(coef(mm), digits = 6)
    res <- rbind(res, data.frame(nm, ll = c(logLik(mm)), t(unname(coef(mm)))))
}
write.csv(res, file.path(out, "mtram.csv"), row.names = FALSE)
cat("lme ML (Lm analogue):", logLik(lme(distance ~ age, random = ~ 1 | Subject, data = d,
                                         method = "ML")),
    " mtram(Lm):", c(logLik(mtram(Lm(distance ~ age, data = d), ~ (1 | Subject), data = d))), "\n")
