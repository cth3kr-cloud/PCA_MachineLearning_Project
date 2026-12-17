import pandas as pd
from sklearn.decomposition import PCA
import os


# ==========================================
# 1. 데이터셋 설정
# ==========================================

dataset_name = "Iris"  # Golub, Iris, Madelon 중 선택

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(project_dir, "data", "processed")

# 데이터셋별 원본 데이터 경로
dataset_dir = os.path.join(processed_dir, dataset_name)

if dataset_name == "Golub":
    data_dir = os.path.join(dataset_dir, "Golub_final")
else:
    data_dir = dataset_dir

train_path = os.path.join(data_dir, "X_train.csv")
test_path = os.path.join(data_dir, "X_test.csv")


# ==========================================
# 2. 데이터 불러오기
# ==========================================

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError(
        f"{dataset_name}의 학습 또는 테스트 데이터를 찾을 수 없습니다.\n"
        f"확인 경로: {data_dir}"
    )

X_train = pd.read_csv(train_path)
X_test = pd.read_csv(test_path)

print("선택한 데이터셋:", dataset_name)
print("학습 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)


# ==========================================
# 3. PCA 수행
# ==========================================

variance_ratios = [0.80, 0.90, 0.95]

pca_results = {}

for ratio in variance_ratios:

    pca = PCA(n_components=ratio)

    # 학습 데이터로 PCA 학습 및 변환
    X_train_pca = pca.fit_transform(X_train)

    # 테스트 데이터는 학습된 PCA로 변환
    X_test_pca = pca.transform(X_test)

    pca_results[ratio] = {
        "pca": pca,
        "X_train": X_train_pca,
        "X_test": X_test_pca
    }

    print(f"\n설명분산 비율 목표: {ratio * 100:.0f}%")
    print("실제 설명분산 비율:", pca.explained_variance_ratio_.sum())
    print("선택된 주성분 개수:", pca.n_components_)
    print("학습 데이터 크기:", X_train_pca.shape)
    print("테스트 데이터 크기:", X_test_pca.shape)


# ==========================================
# 4. PCA 결과 저장
# ==========================================

pca_base_dir = os.path.join(processed_dir, "PCA")

for ratio, result in pca_results.items():

    percentage = int(ratio * 100)

    save_dir = os.path.join(
        pca_base_dir,
        f"{percentage}%",
        dataset_name
    )

    os.makedirs(save_dir, exist_ok=True)

    pd.DataFrame(result["X_train"]).to_csv(
        os.path.join(save_dir, "X_train_pca.csv"),
        index=False
    )

    pd.DataFrame(result["X_test"]).to_csv(
        os.path.join(save_dir, "X_test_pca.csv"),
        index=False
    )

print("\nPCA 데이터셋 저장 완료!")
