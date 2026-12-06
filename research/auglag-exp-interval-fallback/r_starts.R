# Dump R mlt's data-driven start (the theta mlt() hands .mlt_fit) for exported designs.
# Usage: Rscript r_starts.R <dir> <tag> [<tag> ...]  -> <dir>/<tag>.rstart
suppressMessages({library(mlt); library(jsonlite)})
args <- commandArgs(TRUE)
dir <- args[1]
for (tag in args[-1]) {
  d <- read.csv(file.path(dir, paste0(tag, ".csv")))
  meta <- fromJSON(file.path(dir, paste0(tag, ".json")))
  order <- as.integer(meta$job[2])
  d$yS <- survival::Surv(d$lo, d$hi, type = "interval2")
  yv <- numeric_var("yS", support = meta$support, bounds = c(0, Inf))
  xs <- grep("^x", names(d), value = TRUE)
  ss <- grep("^s", names(d), value = TRUE)
  args_ctm <- list(Bernstein_basis(yv, order = order, ui = "increasing"),
                   shifting = as.formula(paste("~", paste(xs, collapse = "+"))),
                   data = d, todistr = "Exponential")
  if (length(ss)) args_ctm$scaling <- as.formula(paste("~", paste(ss, collapse = "+")))
  m <- do.call(ctm, args_ctm)
  start <- NULL
  suppressMessages(trace(mlt:::.mlt_fit, tracer = quote(if (is.null(start)) start <<- theta),
                         print = FALSE))
  invisible(suppressWarnings(tryCatch(
    mlt(m, data = d, offset = d$off, optim = mltoptim()["auglag"]),
    error = function(e) NULL)))
  suppressMessages(untrace(mlt:::.mlt_fit))
  writeLines(sprintf("%.17g", start), file.path(dir, paste0(tag, ".rstart")))
  cat(tag, length(start), "\n")
}
