# & "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" .\data\raw\Golub\download_golub.R
# 사용자 패키지 설치 경로 설정
user_lib <- file.path(Sys.getenv("LOCALAPPDATA"), "R", "library")

dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(user_lib, .libPaths()))

# 패키지 설치
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

if (!requireNamespace("golubEsets", quietly = TRUE)) {
  BiocManager::install("golubEsets", ask = FALSE, update = FALSE)
}

# 데이터 불러오기
library(golubEsets)
library(Biobase)

data("Golub_Merge")

# 유전자 발현 데이터
X <- t(exprs(Golub_Merge))

# 정답 레이블
y <- pData(Golub_Merge)$ALL.AML

# 하나의 데이터프레임으로 합치기
df <- as.data.frame(X)
df$label <- y

# 9. CSV 저장
write.csv(
  df,
  "golub_labeled.csv",
  row.names = FALSE
)

cat("\nCSV 저장 완료!\n")
cat("저장 위치:", getwd(), "\n")