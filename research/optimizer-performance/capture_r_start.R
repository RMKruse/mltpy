# Dry initialization only. The native optimizer returns its input unchanged;
# this object is never reported as a fitted/accepted solution.
set.seed(172)
expressions <- parse(file.path(dirname(commandArgs(trailingOnly=TRUE)[1]),
                              "..", "reference.R"))
env <- new.env(parent=globalenv())
for (expression in expressions) {
  if (is.call(expression) && identical(expression[[1]],as.name("<-")) &&
      identical(expression[[2]],as.name("out"))) break
  eval(expression,envir=env)
}
capture <- function(theta,f,...) list(par=theta,convergence=0L,value=f(theta))
answer <- tryCatch({
  obj <- mlt::mlt(env$saved$m,data=env$saved$d,weights=env$w,offset=env$off,
                  optim=list(capture=capture))
  list(theta=as.numeric(env$toPy(coef(obj))),meaning="native initial parameters, no solve")
},error=function(e) list(error=conditionMessage(e)))
jsonlite::write_json(answer,commandArgs(trailingOnly=TRUE)[2],auto_unbox=TRUE,digits=NA)
