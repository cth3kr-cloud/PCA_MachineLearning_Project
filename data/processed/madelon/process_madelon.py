r"""
Madelon 전처리 (process_Golub.py 와 같은 방식)
------------------------------------------------------------
1. 원본 확인 (결측치, 중복, 상수 특성)
2. 입력 데이터(X)와 레이블(y) 분리
3. 학습/테스트 분할 (80:20, random_state=42, stratify) ← Golub과 동일
4. StandardScaler: 학습 데이터로만 fit, 테스트는 transform만 (데이터 누출 방지)
5. madelon_final/ 폴더에 저장
   - X_train.csv, X_test.csv       : 표준화한 데이터 (Golub과 같은 형식)
   - X_train_unscaled.csv, X_test_unscaled.csv
                                    : 표준화하지 않은 같은 분할 (Madelon 추가분)
     → "표준화 없이 PCA" 가설을 같은 분할로 비교하기 위한 파일

실행 (VS Code): 이 파일을 연 상태에서 오른쪽 위 ▷ (Run Python File)
경로는 이 파일 위치 기준이라 어느 폴더에서 실행해도 같은 곳에 저장된다.
원본 data/raw/madelon/madelon_labeled.csv 는 읽기만 하고 수정하지 않는다.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent              # data/processed/madelon
PROJECT_ROOT = HERE.parents[2]                      # PCA_MachineLearning_Project
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "madelon" / "madelon_labeled.csv"
SAVE_DIR = HERE / "madelon_final"

TEST_SIZE = 0.2
RANDOM_STATE = 42

data = pd.read_csv(RAW_PATH)
print("원본 데이터 크기:", data.shape)

# ==========================================
# 1. 원본 확인
# ==========================================

print("결측치 개수:", int(data.isna().sum().sum()))
print("완전히 같은 행:", int(data.duplicated().sum()))

features_only = data.drop(columns=["label"])
constant_cols = [c for c in features_only.columns if features_only[c].nunique() <= 1]
print("상수 특성(값이 하나뿐인 열):", len(constant_cols))

# Golub의 AFFX 제거처럼 빼야 할 특성은 없으므로 원본을 그대로 쓴다.
# (상수 특성이 있었다면 여기서 제거했을 것)
processed_data = data.drop(columns=constant_cols).copy()


# ==========================================
# 2. 입력 데이터와 레이블 분리
# ==========================================

X = processed_data.drop(columns=["label"])
y = processed_data["label"]          # -1 / +1 그대로 유지
print("특성 수:", X.shape[1])


# ==========================================
# 3. 학습 데이터와 테스트 데이터 분할
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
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
X_train_scaled = scaler.fit_transform(X_train)   # 학습 데이터로 평균·표준편차 계산
X_test_scaled = scaler.transform(X_test)         # 같은 기준으로 테스트 데이터 변환

print("\n학습 데이터 특성별 평균 (일부, 0이어야 함)")
print(X_train_scaled.mean(axis=0)[:5].round(6))
print("학습 데이터 특성별 표준편차 (일부, 1이어야 함)")
print(X_train_scaled.std(axis=0)[:5].round(6))


# ==========================================
# 5. 저장
# ==========================================

SAVE_DIR.mkdir(parents=True, exist_ok=True)

processed_data.to_csv(SAVE_DIR / "madelon_processed.csv", index=False)
pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(SAVE_DIR / "X_train.csv", index=False)
pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(SAVE_DIR / "X_test.csv", index=False)
y_train.to_csv(SAVE_DIR / "y_train.csv", index=False)
y_test.to_csv(SAVE_DIR / "y_test.csv", index=False)

# Madelon 추가분: 표준화하지 않은 같은 분할
X_train.to_csv(SAVE_DIR / "X_train_unscaled.csv", index=False)
X_test.to_csv(SAVE_DIR / "X_test_unscaled.csv", index=False)

print("\n전처리 데이터 저장 완료!")
print("저장 위치:", SAVE_DIR)
