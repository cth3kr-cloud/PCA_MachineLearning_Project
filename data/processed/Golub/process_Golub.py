import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("C:\\Users\cth3k\PycharmProjects\PCA_MachineLearning_Project\data\\raw\Golub\golub_labeled.csv")

# ==========================================
# 1. AFFX 특성 제거
# ==========================================

affx_columns = [
    col for col in data.columns
    if str(col).upper().startswith("AFFX")
]

processed_data = data.drop(columns=affx_columns).copy()

print("AFFX 제거 개수:", len(affx_columns))
print("전처리 후 데이터 크기:", processed_data.shape)


# ==========================================
# 2. 입력 데이터와 레이블 분리
# ==========================================

X = processed_data.drop(columns=["label"])
y = processed_data["label"]


# ==========================================
# 3. 학습 데이터와 테스트 데이터 분할
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n데이터 분할 결과")
print("학습 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)

print("\n학습 데이터 레이블 분포")
print(y_train.value_counts())

print("\n테스트 데이터 레이블 분포")
print(y_test.value_counts())


# ==========================================
# 4. StandardScaler 정규화
# ==========================================

scaler = StandardScaler()

# 학습 데이터로 평균과 표준편차 계산 후 변환
X_train_scaled = scaler.fit_transform(X_train)

# 학습 데이터에서 계산한 기준으로 테스트 데이터 변환
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 5. 결과 확인
# ==========================================

print("\n정규화 후 데이터 크기")
print("학습 데이터:", X_train_scaled.shape)
print("테스트 데이터:", X_test_scaled.shape)

print("\n학습 데이터 특성별 평균 (일부)")
print(X_train_scaled.mean(axis=0)[:5])

print("\n학습 데이터 특성별 표준편차 (일부)")
print(X_train_scaled.std(axis=0)[:5])

# 저장 폴더 생성
save_dir = "Golub_final"
os.makedirs(save_dir, exist_ok=True)

# AFFX 제거 데이터
processed_data.to_csv(
    os.path.join(save_dir, "golub_processed.csv"),
    index=False
)

# 학습 및 테스트 데이터
pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(
    os.path.join(save_dir, "X_train.csv"),
    index=False
)

pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(
    os.path.join(save_dir, "X_test.csv"),
    index=False
)

y_train.to_csv(os.path.join(save_dir, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(save_dir, "y_test.csv"), index=False)

print("\n전처리 데이터 저장 완료!")
print("저장 위치:", save_dir)