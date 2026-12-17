# Fetches the Kaggle stroke data. The data are NOT redistributed in this repo:
# the dataset page says "Use only for educational purposes" and names no open licence.
dest <- "data/stroke.csv"
md5  <- "3f25a4c2f2963d969e1a156c08968577"
page <- "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"
dir.create("data", showWarnings = FALSE)
if (!file.exists(dest)) {
  zip <- tempfile(fileext = ".zip")
  ok <- tryCatch(download.file(
    "https://www.kaggle.com/api/v1/datasets/download/fedesoriano/stroke-prediction-dataset",
    zip, mode = "wb") == 0, error = function(e) FALSE)
  if (!ok) stop("Download failed. Get the CSV by hand from ", page, " and save it as ", dest)
  dir <- tempfile(); unzip(zip, exdir = dir)
  invisible(file.copy(file.path(dir, "healthcare-dataset-stroke-data.csv"), dest))
}
if (unname(tools::md5sum(dest)) != md5)
  warning("The file differs from the version analysed here, so results may not match the README.")
