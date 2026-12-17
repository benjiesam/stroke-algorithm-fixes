# Rscript run_all.R     (about 15 minutes on two cores)
source("R/00_fetch_data.R"); source("R/02_run_cv.R"); source("R/03_evaluate.R"); source("R/04_figures.R")
writeLines(capture.output(sessionInfo()), "output/session_info.txt")
