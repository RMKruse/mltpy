## Probe 04-refits (R side): a transformation forest predicts by one weighted mlt refit
## per new observation. Exports the weights and R's refitted coefficients.
suppressPackageStartupMessages({library("trtf"); library("survival")})
out <- commandArgs(TRUE)[1]
data("GBSG2", package = "TH.data")
e <- subset(GBSG2, cens == 1); e$time <- as.numeric(e$time)
m <- as.mlt(BoxCox(time ~ 1, data = e, support = range(e$time)))
set.seed(29)
s <- system.time(f <- traforest(m, formula = time ~ age + pnodes + horTh + tsize + progrec,
    data = e, ntree = 50, control = partykit::ctree_control(mincriterion = 0, minsplit = 40,
                                                            minbucket = 20)))
nd <- e[1:20, ]
w <- predict(f, newdata = nd, type = "weights")
s2 <- system.time(cf <- do.call("rbind", predict(f, newdata = nd, type = "coef")))
cat("trtf", format(packageVersion("trtf")), " forest s", s[["elapsed"]],
    " 20 refits s", s2[["elapsed"]], "\n")
ll <- sapply(1:20, function(i) c(logLik(m, parm = cf[i, ], w = w[, i])))
write.csv(data.frame(time = e$time), file.path(out, "refit_y.csv"), row.names = FALSE)
write.csv(w, file.path(out, "refit_w.csv"), row.names = FALSE)
write.csv(cbind(ll, cf), file.path(out, "refit_cf.csv"), row.names = FALSE)
cat("nonzero weights per refit:", range(colSums(w > 0)), "\n")
