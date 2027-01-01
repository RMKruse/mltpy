# M3: right-censored stratified Cox models on survival::veteran; exports data, coefficients, logLik.
suppressMessages({library(tram); library(survival)})
out <- commandArgs(TRUE)[1]; options(digits = 17)
d <- veteran; d$celltype <- factor(d$celltype); d$trt <- factor(d$trt)
d$status <- as.integer(d$status == 1 & d$time <= 100); d$time <- pmin(d$time, 100)  # administrative censoring at 100 days
d$S <- with(d, Surv(time, status)); sup <- c(1, 90)
F <- list(strata = S | 0 + celltype ~ 1, stratashift = S | 0 + celltype ~ karno + trt, contrast = S | celltype ~ karno + trt)
res <- NULL
for (k in names(F)) { m <- Coxph(F[[k]], data = d, order = 5, support = sup, log_first = FALSE); mm <- as.mlt(m)
  p <- coef(mm); set.seed(1); p2 <- p + rnorm(length(p), sd = .01)  # a second, non-optimal point
  if (!all(diff(matrix(p2[grep("Bs", names(p2))], nrow = 6)) >= 0) && k != "contrast") p2 <- p * 0.9
  res <- rbind(res, data.frame(model = k, name = names(p), theta = p, theta2 = p2, ll = c(logLik(mm)), ll2 = c(logLik(mm, parm = p2)), conv = mm$convergence)) }
write.csv(res, file.path(out, "m3_coef.csv"), row.names = FALSE)
write.csv(data.frame(time = d$time, status = d$status, cell = as.integer(d$celltype) - 1, karno = d$karno, trt = as.integer(d$trt == "2")), file.path(out, "m3_data.csv"), row.names = FALSE)
print(res[!duplicated(res$model), c("model", "ll", "ll2", "conv")]); print(table(d$status))
