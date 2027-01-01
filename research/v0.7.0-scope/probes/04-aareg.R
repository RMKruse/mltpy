## Probe 04-aareg (R side): tram::Aareg as an interacting mlt model.
## Usage: Rscript 04-aareg.R <outdir>
## Writes the data and the R results that 04-aareg.py compares with.
suppressPackageStartupMessages({library("tram"); library("survival")})
out <- commandArgs(TRUE)[1]
cat("mlt", format(packageVersion("mlt")), "tram", format(packageVersion("tram")),
    "basefun", format(packageVersion("basefun")), "\n")
data("GBSG2", package = "TH.data")
GBSG2$time <- as.numeric(GBSG2$time)
GBSG2$y <- with(GBSG2, Surv(time, cens))
write.csv(data.frame(time = GBSG2$time, cens = GBSG2$cens,
                     horTh = as.integer(GBSG2$horTh == "yes"), age = GBSG2$age),
          file.path(out, "gbsg2.csv"), row.names = FALSE)
show <- function(tag, m, extra = NULL) {
    mm <- as.mlt(m)
    cf <- coef(mm, fixed = TRUE)
    cat("\n==", tag, "\n  logLik", format(c(logLik(mm)), digits = 15), " df",
        attr(logLik(mm), "df"), " conv", mm$convergence, "\n")
    print(signif(matrix(cf, nrow = 7, dimnames = list(paste0("Bs", 1:7), NULL)), 8))
    b <- mm$model$bases$response
    cat("  basis:", class(b)[1], " log_first:", attr(b, "log_first"),
        " fun:", !is.null(attr(b, "fun")),
        " support:", format(unlist(support(as.vars(b)))),
        " bounds:", format(unlist(bounds(as.vars(b)))), "\n")
    cat("  todistr:", mm$model$todistr$name, " fixed:", names(mm$fixed), "\n")
    write.csv(data.frame(name = names(cf), cf = cf, ll = c(logLik(mm)),
                         b = unlist(support(as.vars(b)))[2]),
              file.path(out, paste0(tag, ".csv")), row.names = FALSE)
    invisible(mm)
}
## (1) the help-page model: right-censored data, one binary factor
m1 <- show("aareg_horTh", Aareg(y | horTh ~ 1, data = GBSG2, support = c(1, 1500)))
X <- model.matrix(m1$model, data = data.frame(y = c(10, 20), horTh = GBSG2$horTh[1:2]))
ui <- as(attr(X, "constraint")$ui, "matrix")
cat("  constraint rows:", nrow(ui), " cols:", ncol(ui), "\n")
print(ui[c(1, 7), c(1, 2, 8, 9)])
cat("  min constraint slack:", min(ui %*% coef(m1, fixed = TRUE)), "\n")
## (2) one numeric covariate: x-basis (1, age), constraint at min/max age
m2 <- show("aareg_age", Aareg(y | age ~ 1, data = GBSG2, support = c(1, 1500)))
## (3) two covariates: additive x-basis (1, horTh, age), 4 corner rows
m3 <- show("aareg_two", Aareg(y | horTh + age ~ 1, data = GBSG2,
                              support = c(1, 1500)))
X <- model.matrix(m3$model, data = data.frame(y = c(10, 20), GBSG2[1:2, c("horTh", "age")]))
cat("  constraint rows:", nrow(attr(X, "constraint")$ui), "for", ncol(X), "parameters\n")
## (4) uncensored subset, default support
ex <- subset(GBSG2, cens == 1)
write.csv(data.frame(time = ex$time, horTh = as.integer(ex$horTh == "yes"),
                     age = ex$age), file.path(out, "exact.csv"), row.names = FALSE)
s <- c(1, max(ex$time))
m4 <- show("aareg_exact_horTh", Aareg(time | horTh ~ 1, data = ex, support = s,
                                      bounds = c(0, Inf)))
m5 <- show("aareg_exact_age", Aareg(time | age ~ 1, data = ex, support = s,
                                    bounds = c(0, Inf)))
## (5) default call without support=
m6 <- show("aareg_default", Aareg(y | horTh ~ 1, data = GBSG2))
## (6) support covering every observation, so that no row is extrapolated
su <- c(1, max(GBSG2$time))
m7 <- show("aareg_full_horTh", Aareg(y | horTh ~ 1, data = GBSG2, support = su))
m8 <- show("aareg_full_age", Aareg(y | age ~ 1, data = GBSG2, support = su))
m9 <- show("aareg_full_two", Aareg(y | horTh + age ~ 1, data = GBSG2, support = su))
