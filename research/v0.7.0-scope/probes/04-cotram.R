## Probe 04-cotram (R side): cotram::cotram = interval-censored tram on log(y + 1).
## Usage: R_LIBS=<rlib> Rscript 04-cotram.R <outdir>
suppressPackageStartupMessages(library("cotram"))
out <- commandArgs(TRUE)[1]
cat("cotram", format(packageVersion("cotram")), "mlt", format(packageVersion("mlt")),
    "tram", format(packageVersion("tram")), "\n")
data("birds", package = "TH.data")
xn <- c("AOT", "AFS", "GST", "DBH", "DWC", "LOG")
write.csv(birds[, c("SG5", xn)], file.path(out, "birds.csv"), row.names = FALSE)
cat("n", nrow(birds), " counts", range(birds$SG5), " q90", quantile(birds$SG5, .9), "\n")
fm <- SG5 ~ AOT + AFS + GST + DBH + DWC + LOG
res <- NULL
for (method in c("logit", "cloglog", "loglog", "probit"))
    for (lf in c(TRUE, FALSE)) for (pr in c(1, .9)) {
        m <- suppressMessages(cotram(fm, data = birds, method = method,
                                     log_first = lf, prob = pr))
        mm <- as.mlt(m)
        res <- rbind(res, data.frame(method, lf, pr, ll = c(logLik(mm)),
            conv = mm$convergence, a = m$support[1], b = m$support[2],
            t(setNames(coef(mm), c(paste0("th", 1:7), xn))),
            lr = -2 * c(logLik(as.mlt(m$nullmodel)) - logLik(mm))))
    }
write.csv(res, file.path(out, "cotram.csv"), row.names = FALSE, quote = FALSE)
print(res[, c("method", "lf", "pr", "ll", "conv", "a", "b", "AOT", "lr")], digits = 9)
m <- suppressMessages(cotram(fm, data = birds, prob = 1))
d <- predict(m, newdata = birds[1:2, ], q = 0:3, type = "density")
print(d, digits = 9)
write.csv(d, file.path(out, "cotram_dens.csv"), row.names = FALSE)
## strata: the interacting form needs a censored interaction
birds$g <- factor(birds$LOG > median(birds$LOG))
ms <- suppressMessages(cotram(SG5 | g ~ AOT, data = birds))
cat("strata: logLik", c(logLik(ms)), " npar", length(coef(as.mlt(ms))), "\n")
