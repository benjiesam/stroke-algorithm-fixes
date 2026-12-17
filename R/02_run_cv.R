# Ten repeats of stratified five fold cross validation. All tuning happens inside
# the training part of each fold. Finished folds are cached, so a stopped run resumes.
source("R/01_models.R")
REPEATS <- 10; K <- 5; SEED <- 20261217
d <- load_stroke(); dir.create("output/folds", showWarnings = FALSE, recursive = TRUE)
assign_folds <- lapply(seq_len(REPEATS), function(r) { set.seed(SEED + r); folds(d$stroke, K) })
jobs <- expand.grid(k = seq_len(K), r = seq_len(REPEATS))
one <- function(j) {
  out <- sprintf("output/folds/fold_%02d_%d.rds", jobs$r[j], jobs$k[j])
  if (file.exists(out)) return(invisible())
  te_i <- which(assign_folds[[jobs$r[j]]] == jobs$k[j])
  s <- impute(d[-te_i, ], d[te_i, ])
  res <- lapply(seq_along(MODELS), function(m) {
    set.seed(SEED + 1000 * j + m); t0 <- proc.time()[[3]]
    p <- as.vector(MODELS[[m]](s$tr, s$te)); stopifnot(length(p) == length(te_i), !anyNA(p))
    list(p = p, sec = proc.time()[[3]] - t0) })
  saveRDS(list(i = te_i, r = jobs$r[j], p = setNames(lapply(res, `[[`, "p"), names(MODELS)),
               sec = setNames(sapply(res, `[[`, "sec"), names(MODELS))), out)
}
st <- parallel::mclapply(seq_len(nrow(jobs)), one, mc.cores = max(1, parallel::detectCores()), mc.preschedule = FALSE)
bad <- Filter(function(x) inherits(x, "try-error"), st); if (length(bad)) stop(bad[[1]])
P <- lapply(names(MODELS), function(m) matrix(NA_real_, nrow(d), REPEATS)); names(P) <- names(MODELS)
for (f in list.files("output/folds", full.names = TRUE)) { z <- readRDS(f)
  for (m in names(MODELS)) P[[m]][z$i, z$r] <- z$p[[m]] }
stopifnot(!anyNA(unlist(P)))
saveRDS(list(P = P, y = d$stroke), "output/oof_predictions.rds")
