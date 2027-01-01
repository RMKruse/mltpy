## Probe 04-strata-shift (R side): y | s ~ x, one baseline per stratum plus a common shift.
suppressPackageStartupMessages({library("tram"); library("survival")})
out <- commandArgs(TRUE)[1]
data("GBSG2", package = "TH.data")
e <- subset(GBSG2, cens == 1); e$time <- as.numeric(e$time)
write.csv(data.frame(time = e$time, s = as.integer(e$horTh == "yes"), age = e$age,
                     pnodes = e$pnodes), file.path(out, "strata.csv"), row.names = FALSE)
su <- range(e$time)
m0 <- BoxCox(time | horTh ~ 1, data = e, support = su)
m1 <- BoxCox(time | horTh ~ age + pnodes, data = e, support = su)
m2 <- BoxCox(time | 0 + horTh ~ age + pnodes, data = e, support = su)
for (m in list(m0, m1, m2)) cat(deparse(m$call$formula), " logLik",
    format(c(logLik(m)), digits = 12), " npar", length(coef(as.mlt(m))), " shift",
    format(coef(m), digits = 8), "\n")
