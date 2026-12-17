import pandas as pd
data = pd.read_csv("C:\\Users\cth3k\PycharmProjects\PCA_MachineLearning_Project\data\\raw\Golub\golub_labeled.csv")
# AFFX로 시작하는 특성 확인

affx_columns = [
    col for col in data.columns
    if str(col).upper().startswith("AFFX")
]

print("전체 특성 수:", data.shape[1] - 1)
print("AFFX 특성 수:", len(affx_columns))
print("\nAFFX 특성 목록:")

for col in affx_columns:
    print(col)