
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. 데이터 경로 설정
# ==========================================

# 현재 파일 위치:
# data/processed/Golub/process_official_Golub.py

project_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

data_dir = os.path.join(
    project_dir,
    "data",
    "raw",
    "Golub"
)

train_path = os.path.join(
    data_dir,
    "golub_official_train.csv"
)

test_path = os.path.join(
    data_dir,
    "golub_official_test.csv"
)

save_dir = os.path.join(
    project_dir,
    "data",
    "processed",
    "Golub",
    "Golub_official_final"
)

os.makedirs(save_dir, exist_ok=True)

# 경로 확인
print("프로젝트 경로:", project_dir)
print("학습 데이터 경로:", train_path)
print("테스트 데이터 경로:", test_path)
print("저장 경로:", save_dir)

# 파일 존재 여부 확인
if not os.path.exists(train_path):
    raise FileNotFoundError(
        f"공식 학습 데이터 파일을 찾을 수 없습니다: {train_path}"
    )

if not os.path.exists(test_path):
    raise FileNotFoundError(
        f"공식 테스트 데이터 파일을 찾을 수 없습니다: {test_path}"
    )
# ==========================================
# 2. 공식 학습 및 테스트 데이터 불러오기
# ==========================================

train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)

print("원본 학습 데이터 크기:", train_data.shape)
print("원본 테스트 데이터 크기:", test_data.shape)

# ==========================================
# 3. AFFX 특성 제거
# ==========================================

affx_columns = [
    col for col in train_data.columns
    if str(col).upper().startswith("AFFX")
]

# 학습 및 테스트 데이터에 동일한 특성 제거
train_data = train_data.drop(
    columns=affx_columns
).copy()

test_data = test_data.drop(
    columns=affx_columns
).copy()

print("\nAFFX 제거 개수:", len(affx_columns))

# ==========================================
# 4. 학습 및 테스트 데이터 분리
# ==========================================

X_train = train_data.drop(columns=["label"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label"])
y_test = test_data["label"]

# ==========================================
# 5. 특성 구조 검증
# ==========================================

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "학습 데이터와 테스트 데이터의 특성 이름 또는 순서가 다릅니다."
    )

if X_train.shape[1] != X_test.shape[1]:
    raise ValueError(
        "학습 데이터와 테스트 데이터의 특성 개수가 다릅니다."
    )

if X_train.isnull().values.any() or X_test.isnull().values.any():
    raise ValueError("결측값이 존재합니다.")

print("\n특성 구조 검증 완료")
print("학습 특성 개수:", X_train.shape[1])
print("테스트 특성 개수:", X_test.shape[1])

# ==========================================
# 6. StandardScaler 적용
# ==========================================

scaler = StandardScaler()

# 학습 데이터로만 평균과 표준편차 계산
X_train_scaled = scaler.fit_transform(X_train)

# 학습 데이터의 기준을 테스트 데이터에도 적용
X_test_scaled = scaler.transform(X_test)

# DataFrame으로 변환
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns,
    index=X_train.index
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns,
    index=X_test.index
)

# ==========================================
# 7. 전처리 결과 저장
# ==========================================

# AFFX 제거된 전체 공식 학습 및 테스트 데이터
train_data.to_csv(
    os.path.join(save_dir, "golub_official_train_processed.csv"),
    index=False
)

test_data.to_csv(
    os.path.join(save_dir, "golub_official_test_processed.csv"),
    index=False
)

# 표준화된 특성 데이터
X_train_scaled.to_csv(
    os.path.join(save_dir, "X_train.csv"),
    index=False
)

X_test_scaled.to_csv(
    os.path.join(save_dir, "X_test.csv"),
    index=False
)

# 레이블 데이터
y_train.to_csv(
    os.path.join(save_dir, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(save_dir, "y_test.csv"),
    index=False
)

# ==========================================
# 8. 전처리 결과 검증
# ==========================================

print("\n========== 전처리 결과 ==========")

print("\n학습 데이터:", X_train_scaled.shape)
print("테스트 데이터:", X_test_scaled.shape)

print("\n학습 레이블 분포:")
print(y_train.value_counts())

print("\n테스트 레이블 분포:")
print(y_test.value_counts())

print("\n학습 데이터 평균 (일부):")
print(X_train_scaled.mean().head())

print("\n학습 데이터 표준편차 (일부):")
print(X_train_scaled.std(ddof=0).head())

print("\n테스트 데이터 평균 (일부):")
print(X_test_scaled.mean().head())

print("\n저장 경로:", save_dir)

print("\n공식 Golub 데이터 전처리 완료!")
