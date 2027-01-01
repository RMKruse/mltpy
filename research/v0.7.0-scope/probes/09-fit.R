# Fit the 09 corpus with one mlt version and the given optimiser configurations.
#   [R_LIBS=<mlt 1.9 library>] Rscript 09-fit.R <data dir> <out.json> <cfg,cfg,...> [pattern]
# Configurations: "default" is mlt()'s own default for the model; "totp" is
# mltoptim(TOTP = TRUE); any other name is that single optimiser of mltoptim().
# "tight" is mltoptim(abstol = 1e-12, reltol = 1e-12); "noauglag" is
# mltoptim(auglag = NULL), the cascade that starts with the active set.
# Every fit is timed around mlt() alone, REPS times (median; default 1).
here <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(here, '09-models.R'))
a <- commandArgs(TRUE)
reps <- as.integer(Sys.getenv("REPS", "1"))
cfgs <- strsplit(a[3], ",")[[1]]
files <- sort(list.files(a[1], pattern = "\\.json$"))
if (length(a) > 3) files <- grep(a[4], files, value = TRUE)
out <- list()
for (f in files) {
  s <- fromJSON(file.path(a[1], f))
  b <- build(s)
  for (cfg in cfgs) {
    warn <- character()
    opt <- if (cfg == "default") NULL else switch(cfg, totp = mltoptim(TOTP = TRUE),
      tight = mltoptim(abstol = 1e-12, reltol = 1e-12), noauglag = mltoptim(auglag = NULL), mltoptim()[cfg])
    args <- list(b$m, data = b$d)
    if (!is.null(opt)) args$optim <- opt
    t0 <- proc.time()[["elapsed"]]
    fit <- tryCatch(withCallingHandlers(do.call(mlt, args), warning = function(w) {
      warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning")}),
      error = function(e) conditionMessage(e))
    sec <- proc.time()[["elapsed"]] - t0
    if (!is.character(fit) && reps > 1) for (k in seq_len(reps - 1)) {
      t0 <- proc.time()[["elapsed"]]; suppressWarnings(do.call(mlt, args))
      sec <- c(sec, proc.time()[["elapsed"]] - t0)
    }
    sec <- median(sec)
    r <- list(file = f, cfg = cfg, seconds = sec, warnings = unique(warn))
    if (is.character(fit)) r$error <- fit else {
      th <- coef(fit)
      r$convergence <- fit$convergence
      r$theta <- to_py(th, s)
      r$loglik <- tryCatch(as.numeric(logLik(fit)), error = function(e) NA)
      # the score sum from R's own estfun, on mltpy's layout
      r$score <- tryCatch(to_py(colSums(estfun(fit)), s), error = function(e) NULL)
      if (!is.null(fit$totp)) r$totp <- cbind(optimiser = rownames(fit$totp), fit$totp)
    }
    out[[length(out) + 1]] <- r
  }
  cat(f, "\n", file = stderr())
}
writeLines(toJSON(list(mlt = as.character(packageVersion("mlt")), basefun = as.character(packageVersion("basefun")),
  R = R.version.string, fits = out), auto_unbox = TRUE, digits = NA, null = "null", na = "string"), a[2])
