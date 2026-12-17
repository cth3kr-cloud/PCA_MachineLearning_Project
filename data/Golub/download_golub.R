install.packages("EMMIXgene")

library(EMMIXgene)

data("golub_data")

# 데이터 크기 확인
print(dim(golub_data))

# CSV 저장
write.csv(
  t(golub_data),
  "golub_data.csv",
  row.names = FALSE
)