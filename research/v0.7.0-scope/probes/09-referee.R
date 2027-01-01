# R's own log-likelihood at mltpy's (and R's) points: is a gap real in R too?
#   Rscript 09-referee.R <data dir> <evaluate.json> <out.csv>
here <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(here, "09-models.R"))
a <- commandArgs(TRUE)
recs <- fromJSON(a[2], simplifyVector = FALSE)$records
recs <- Filter(function(r) !is.null(r$theta) && !is.null(r$nll), recs)
out <- list(); last <- ""
for (r in recs) {
  if (r$file != last) {
    s <- fromJSON(file.path(a[1], r$file)); b <- build(s)
    m0 <- suppressWarnings(mlt(b$m, data = b$d, dofit = FALSE)); last <- r$file
  }
  th <- to_r(vapply(r$theta, as.numeric, 0), s); names(th) <- names(coef(m0))
  coef(m0) <- th
  sc <- tryCatch(max(abs(to_py(colSums(estfun(m0, parm = th, w = rep(1, nrow(b$d)))), s))), error = function(e) NA)
  ll <- as.numeric(logLik(m0, parm = th, w = rep(1, nrow(b$d))))
  out[[length(out) + 1]] <- data.frame(file = r$file, who = r$who, nll_mltpy = r$nll, nll_R = -ll,
                                       diff = r$nll + ll, reported_ll = if (is.null(r$r_loglik)) NA else r$r_loglik)
}
write.csv(do.call(rbind, out), a[3], row.names = FALSE)
cat("max |NLL(mltpy) - NLL(R)| at the same theta:", max(abs(do.call(rbind, out)$diff)), "\n")
