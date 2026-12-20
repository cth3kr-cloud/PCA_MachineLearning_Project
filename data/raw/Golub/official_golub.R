
# ==========================================
# 1. 사용자 라이브러리 경로 설정
# ==========================================

user_lib <- file.path(
  Sys.getenv("LOCALAPPDATA"),
  "R",
  "library"
)

dir.create(
  user_lib,
  recursive = TRUE,
  showWarnings = FALSE
)

.libPaths(c(user_lib, .libPaths()))

# ==========================================
# 2. BiocManager 설치 확인
# ==========================================

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages(
    "BiocManager",
    lib = user_lib
  )
}

# ==========================================
# 3. golubEsets 설치 확인
# ==========================================

if (!requireNamespace("golubEsets", quietly = TRUE)) {
  BiocManager::install(
    "golubEsets",
    lib = user_lib,
    ask = FALSE,
    update = FALSE
  )
}

# ==========================================
# 4. 패키지 불러오기
# ==========================================

library(golubEsets, lib.loc = user_lib)
library(Biobase, lib.loc = user_lib)

cat("golubEsets 패키지 로드 성공!\n")



library(golubEsets)
library(Biobase)
# 공식 학습 및 테스트 데이터 불러오기
data("Golub_Train")
data("Golub_Test")

# ==========================================
# 1. 공식 학습 데이터 추출
# ==========================================

train_expr <- exprs(Golub_Train)
train_meta <- pData(Golub_Train)

# 표본 순서 확인
stopifnot(
  identical(colnames(train_expr), rownames(train_meta))
)

train_df <- as.data.frame(
  t(train_expr),
  check.names = FALSE
)

train_df$label <- as.character(train_meta$ALL.AML)

# ==========================================
# 2. 공식 테스트 데이터 추출
# ==========================================

test_expr <- exprs(Golub_Test)
test_meta <- pData(Golub_Test)

# 표본 순서 확인
stopifnot(
  identical(colnames(test_expr), rownames(test_meta))
)

test_df <- as.data.frame(
  t(test_expr),
  check.names = FALSE
)

test_df$label <- as.character(test_meta$ALL.AML)

# ==========================================
# 3. 데이터 저장
# ==========================================

output_dir <- "data/raw/Golub"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

write.csv(
  train_df,
  file.path(output_dir, "golub_official_train.csv"),
  row.names = FALSE
)

write.csv(
  test_df,
  file.path(output_dir, "golub_official_test.csv"),
  row.names = FALSE
)

# ==========================================
# 4. 데이터 확인
# ==========================================

cat("공식 학습 데이터 크기:", dim(train_df), "\n")
cat("공식 테스트 데이터 크기:", dim(test_df), "\n")

cat("\n학습 레이블 분포:\n")
print(table(train_df$label))

cat("\n테스트 레이블 분포:\n")
print(table(test_df$label))
