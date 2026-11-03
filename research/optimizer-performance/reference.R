# Installed mlt likelihood/score, with native public fitting or explicitly
# Python-equivalent constraints. No runtime dependency of the Python package.
suppressMessages({library(mlt); library(jsonlite)})
args <- commandArgs(trailingOnly=TRUE)
cs <- fromJSON(args[1], simplifyVector=FALSE)
job <- fromJSON(args[3])
num <- function(v) if (is.null(v)) NULL else vapply(v, function(z) {
  if (is.character(z)) as.numeric(sub("inf", "Inf", z)) else as.numeric(z)
}, 0)
mat <- function(v) if (is.null(v)) NULL else do.call(rbind,lapply(v,num))
ex <- num(cs$exact); lo <- num(cs$lower); up <- num(cs$upper)
n <- length(ex); X <- mat(cs$X); Xs <- mat(cs$scaling)
w <- num(cs$weights); off <- num(cs$offset); initial <- num(cs$anchor)
A <- mat(cs$A); rhs <- num(cs$b); p <- cs$p; q <- cs$q
perm <- seq_along(initial)
if (isTRUE(cs$interaction)) perm[seq_len(p*q)] <- as.vector(t(matrix(seq_len(p*q),nrow=q)))
toR <- function(t) t[perm]
toPy <- function(t) t[order(perm)]
toPyMat <- function(M) M[,order(perm),drop=FALSE]

setup <- function() {
  d <- data.frame(id=seq_len(n))
  cens <- !is.finite(ex)
  d$y <- R(object=ifelse(cens,NA,ex),cleft=ifelse(cens,lo,NA),
           cright=ifelse(cens,up,NA),
           tleft=if(is.null(cs$trunc_lower)) NA else num(cs$trunc_lower),
           tright=if(is.null(cs$trunc_upper)) NA else num(cs$trunc_upper))
  if (!is.null(X)) for (j in seq_len(ncol(X))) d[[paste0("x",j)]] <- X[,j]
  if (!is.null(Xs)) for (j in seq_len(ncol(Xs))) d[[paste0("s",j)]] <- Xs[,j]
  B <- Bernstein_basis(numeric_var("y", support=num(cs$support),bounds=c(-Inf,Inf)),order=cs$order,ui="increasing")
  shift <- if (is.null(X) || isTRUE(cs$interaction)) NULL else reformulate(paste0("x",seq_len(ncol(X))))
  scale <- if (is.null(Xs)) NULL else reformulate(paste0("s",seq_len(ncol(Xs))))
  inter <- if (!isTRUE(cs$interaction)) NULL else Bernstein_basis(numeric_var("x1",support=num(cs$xsupport)),order=cs$xorder)
  m <- ctm(B, interacting=inter, shifting=shift, scaling=scale, data=d,
           todistr=cs$rdist, sumconstr=FALSE)
  list(m=m,d=d,fit=mlt(m,data=d,weights=w,offset=off,dofit=FALSE))
}
saved <- setup()
stopifnot(length(coef(saved$fit))==length(initial))
rows <- function(t) as.numeric(saved$fit$logliki(toR(t),weights=rep(1,n)))
score <- function(t) toPyMat(saved$fit$scorei(toR(t),weights=rep(1,n)))
map <- list(perm_python_to_R=perm, coefficient_names=names(coef(saved$fit)),
            ready_rss_kib=as.numeric(system(paste("ps -o rss= -p",Sys.getpid()),intern=TRUE)),
            rows=rows(initial),gradient=-colSums(score(initial)*w),
            h=tryCatch({
              f<-saved$fit; t<-toR(initial); names(t)<-names(coef(f)); coef(f)<-t
              nd<-saved$d; nd$y<-ifelse(is.finite(ex),ex,ifelse(is.finite(lo),lo,up))
              as.numeric(predict(f,newdata=nd,type="trafo"))+off
            },error=function(e) conditionMessage(e)))

hin <- function(t) {
  g <- as.numeric(A %*% t-rhs)
  if (cs$rdist=="Exponential") {
    if (isTRUE(cs$interaction)) {
      g<-c(g,as.numeric(mat(cs$bx) %*% t[seq_len(q)])+off)
    } else {
      beta<-if(is.null(X)) rep(0,n) else as.numeric(X %*% t[p+seq_len(ncol(X))])
      fac<-if(is.null(Xs)) rep(1,n) else exp(.5*as.numeric(Xs %*% tail(t,ncol(Xs))))
      g<-c(g,t[1]*fac+beta+off)
    }
  }
  g
}
jac <- function(t) {
  J<-A
  if(cs$rdist=="Exponential") {
    S<-matrix(0,n,length(t))
    if(isTRUE(cs$interaction)) S[,seq_len(q)]<-mat(cs$bx) else {
      fac<-if(is.null(Xs)) rep(1,n) else exp(.5*as.numeric(Xs %*% tail(t,ncol(Xs))))
      S[,1]<-fac
      if(!is.null(X)) S[,p+seq_len(ncol(X))]<-X
      if(!is.null(Xs)) S[,(length(t)-ncol(Xs)+1):length(t)]<-.5*t[1]*fac*Xs
    }
    J<-rbind(J,S)
  }
  J
}

out<-list()
reps<-if(job$kind=="warm") 11L else 1L
for(rep in seq_len(reps)) {
  counts<-c(objective=0,gradient=0,constraint=0,jacobian=0)
  fn<-function(t) {counts[1]<<-counts[1]+1; -sum(w*rows(t))}
  gr<-function(t) {counts[2]<<-counts[2]+1; -colSums(score(t)*w)}
  hi<-function(t) {counts[3]<<-counts[3]+1; hin(t)}
  hj<-function(t) {counts[4]<<-counts[4]+1; jac(t)}
  warned<-character()
  started<-proc.time()[["elapsed"]]
  ans<-tryCatch(withCallingHandlers({
    setTimeLimit(elapsed=90,transient=TRUE)
    if(job$population=="r_prepared") {
      alabama::auglag(initial,fn=fn,gr=gr,hin=hi,hin.jac=hj,
        control.outer=list(trace=FALSE,eps=1e-9,itmax=200,kkt2.check=FALSE),
        control.optim=list(maxit=2000,reltol=1e-12))
    } else {
      s<-setup()
      mlt(s$m,data=s$d,weights=w,offset=off)
    }
  },warning=function(w) {warned<<-c(warned,conditionMessage(w)); invokeRestart("muffleWarning")}),
  error=function(e) list(error=conditionMessage(e)))
  elapsed<-proc.time()[["elapsed"]]-started
  setTimeLimit(cpu=Inf,elapsed=Inf,transient=FALSE)
  if(!is.null(ans$error)) r<-list(outcome="exception",error=ans$error) else {
    t<-if(job$population=="r_prepared") ans$par else toPy(coef(ans))
    r<-list(outcome="returned",theta=as.numeric(t),raw_success=ans$convergence==0,
            convergence=ans$convergence,rows=rows(t),gradient=-colSums(score(t)*w),
            counts=if(job$population=="r_prepared") as.list(counts) else NULL,
            hin=hin(t),hin_jac=jac(t),
            message=if(is.null(ans$message)) "" else ans$message)
  }
  r$fit_s<-elapsed; r$warnings<-as.list(table(warned))
  r$warmup<-job$kind=="warm" && rep==1
  r$repetition<-if(job$kind=="warm") rep-2 else job$repetition
  out[[length(out)+1]]<-r
}
writeLines(toJSON(list(records=out,map=map,environment=list(
  R=R.version.string,mlt=as.character(packageVersion("mlt")),
  basefun=as.character(packageVersion("basefun")),alabama=as.character(packageVersion("alabama")),
  session=capture.output(sessionInfo()),threads=Sys.getenv(c("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
)),auto_unbox=TRUE,digits=NA,na="string"),args[2])
