
import os
import pandas as pd
from sklearn.decomposition import PCA

# ==========================================
# 1. 프로젝트 및 데이터 경로 설정
# ==========================================

# 현재 파일 위치:
# data/PCA/PCA_official_application.py

project_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

dataset_name = "Golub_official"

data_dir = os.path.join(
    project_dir,
    "data",
    "processed",
    "Golub",
    "Golub_official_final"
)

X_train_path = os.path.join(data_dir, "X_train.csv")
X_test_path = os.path.join(data_dir, "X_test.csv")

print("프로젝트 경로:", project_dir)
print("학습 데이터 경로:", X_train_path)
print("테스트 데이터 경로:", X_test_path)

if not os.path.exists(X_train_path):
    raise FileNotFoundError(f"학습 데이터 파일 없음: {X_train_path}")

if not os.path.exists(X_test_path):
    raise FileNotFoundError(f"테스트 데이터 파일 없음: {X_test_path}")

# ==========================================
# 2. 데이터 불러오기
# ==========================================

X_train = pd.read_csv(X_train_path)
X_test = pd.read_csv(X_test_path)

print("원본 학습 데이터 크기:", X_train.shape)
print("원본 테스트 데이터 크기:", X_test.shape)

# ==========================================
# 3. 데이터 구조 검증
# ==========================================

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "학습 데이터와 테스트 데이터의 특성 구조가 다릅니다."
    )

if X_train.isnull().values.any() or X_test.isnull().values.any():
    raise ValueError("결측값이 존재합니다.")

# ==========================================
# 4. PCA 적용
# ==========================================

# 설명분산 보존 비율
variance_conditions = [80, 90, 95]

for percentage in variance_conditions:

    print("\n" + "=" * 50)
    print(f"PCA 설명분산 보존 비율: {percentage}%")
    print("=" * 50)

    # PCA 모델 생성
    pca = PCA(
        n_components=percentage / 100,
        svd_solver="full"
    )

    # 학습 데이터로만 PCA 학습 및 변환
    X_train_pca = pca.fit_transform(X_train)

    # 학습 데이터에서 학습한 PCA로 테스트 데이터 변환
    X_test_pca = pca.transform(X_test)

    # ==========================================
    # 5. DataFrame 변환
    # ==========================================

    feature_names = [
        f"PC{i + 1}"
        for i in range(X_train_pca.shape[1])
    ]

    X_train_pca = pd.DataFrame(
        X_train_pca,
        columns=feature_names
    )

    X_test_pca = pd.DataFrame(
        X_test_pca,
        columns=feature_names
    )

    # ==========================================
    # 6. 결과 저장
    # ==========================================

    save_dir = os.path.join(
        project_dir,
        "data",
        "PCA",
        f"{percentage}%",
        dataset_name
    )

    os.makedirs(save_dir, exist_ok=True)

    X_train_pca.to_csv(
        os.path.join(save_dir, "X_train_pca.csv"),
        index=False
    )

    X_test_pca.to_csv(
        os.path.join(save_dir, "X_test_pca.csv"),
        index=False
    )

    # ==========================================
    # 7. PCA 결과 확인
    # ==========================================

    print("학습 데이터 PCA 크기:", X_train_pca.shape)
    print("테스트 데이터 PCA 크기:", X_test_pca.shape)

    print(
        "실제 누적 설명분산 비율:",
        round(pca.explained_variance_ratio_.sum() * 100, 4),
        "%"
    )

    print("선택된 주성분 개수:", pca.n_components_)

    print(
        "차원 축소율:",
        round(
            (1 - pca.n_components_ / X_train.shape[1]) * 100,
            4
        ),
        "%"
    )

    print("저장 경로:", save_dir)

print("\n공식 Golub 데이터 PCA 처리 완료!")
