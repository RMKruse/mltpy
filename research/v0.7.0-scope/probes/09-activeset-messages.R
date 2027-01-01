# Why do mlt 1.9-0's active-set optimisers stop? .ActiveSet's own message is
# dropped by its wrapper (mltoptim.R:364), so it is printed by a trace here.
#   R_LIBS=<mlt 1.9 library> Rscript 09-activeset-messages.R <data dir>
here <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(here, "09-models.R"))
invisible(suppressMessages(trace(mlt:::.ActiveSet, exit = quote({rv <- returnValue()
  if (is.list(rv)) cat("  ", if (rv$convergence) "FAIL" else "ok", "|", rv$message, "| working-set iterations", rv$iterations, "\n")}),
  print = FALSE, where = asNamespace("mlt"))))
D <- commandArgs(TRUE)[1]
for (f in list.files(D, pattern = "__0\\.json$")) {
  if (startsWith(f, "x_n20000")) next
  s <- fromJSON(file.path(D, f)); b <- build(s)
  for (o in c("activeset_nlminb", "activeset_NewtonRaphson")) { cat(sub("__0.json", "", f), o, "\n")
    msg <- capture.output(try(suppressWarnings(mlt(b$m, data = b$d, optim = mltoptim()[o]))), type = "message")
    if (length(msg)) cat("   FAIL |", gsub("\\s+", " ", paste(msg, collapse = " ")), "\n") }
}
