r"""
PCA 적용 (설명분산 80% / 90% / 95%)
------------------------------------------------------------
- 입력: data/processed/<데이터셋>/<데이터셋>_final/X_train.csv, X_test.csv (표준화된 데이터)
- 출력: data/PCA/<비율>%/<데이터셋>/X_train_pca.csv, X_test_pca.csv
        data/PCA/pca_summary_<데이터셋>.csv  (비율별 주성분 개수와 실제 설명분산)
- 학습 데이터로만 PCA를 fit 하고(fit_transform), 테스트 데이터는 transform 만 한다.

실행 (VS Code): 이 파일을 연 상태에서 오른쪽 위 ▷ (Run Python File)
경로는 이 파일 위치 기준이라 어느 컴퓨터, 어느 폴더에서 실행해도 같은 곳에 저장된다.
"""
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA


# ==========================================
# 1. 설정
# ==========================================

# 처리할 데이터셋 (data/processed 아래 폴더 이름과 같게)
# Golub 결과는 이미 data/PCA/<비율>%/Golub 에 있으므로 기본값에서는 뺐다.
# 다시 만들고 싶으면 "Golub" 을 목록에 추가하면 된다.
DATASETS = ["Iris", "madelon"]

VARIANCE_RATIOS = [0.80, 0.90, 0.95]

PCA_DIR = Path(__file__).resolve().parent          # data/PCA
DATA_DIR = PCA_DIR.parent                          # data
PROCESSED_DIR = DATA_DIR / "processed"


for dataset_name in DATASETS:

    # ==========================================
    # 2. 데이터 불러오기
    # ==========================================

    data_dir = PROCESSED_DIR / dataset_name / f"{dataset_name}_final"
    train_path = data_dir / "X_train.csv"
    test_path = data_dir / "X_test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"{dataset_name}의 학습 또는 테스트 데이터를 찾을 수 없습니다.\n"
            f"확인 경로: {data_dir}\n"
            f"→ 먼저 data/processed/{dataset_name}/process_{dataset_name}.py 를 실행하세요."
        )

    X_train = pd.read_csv(train_path)
    X_test = pd.read_csv(test_path)

    print("\n" + "=" * 50)
    print("데이터셋:", dataset_name)
    print("학습 데이터:", X_train.shape, "/ 테스트 데이터:", X_test.shape)


    # ==========================================
    # 3. PCA 수행 및 저장
    # ==========================================

    summary_rows = []

    for ratio in VARIANCE_RATIOS:

        pca = PCA(n_components=ratio)

        X_train_pca = pca.fit_transform(X_train)   # 학습 데이터로 주성분 찾기 + 변환
        X_test_pca = pca.transform(X_test)         # 같은 주성분으로 테스트 데이터 변환

        actual = pca.explained_variance_ratio_.sum()
        k = pca.n_components_

        print(f"\n설명분산 목표 {ratio * 100:.0f}% → 주성분 {k}개 (실제 {actual * 100:.2f}%)")
        print("  학습:", X_train_pca.shape, "/ 테스트:", X_test_pca.shape)

        save_dir = PCA_DIR / f"{int(ratio * 100)}%" / dataset_name
        save_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(X_train_pca).to_csv(save_dir / "X_train_pca.csv", index=False)
        pd.DataFrame(X_test_pca).to_csv(save_dir / "X_test_pca.csv", index=False)

        summary_rows.append({
            "dataset": dataset_name,
            "target_ratio": ratio,
            "n_components": k,
            "original_features": X_train.shape[1],
            "actual_explained_ratio": round(float(actual), 6),
        })

    summary_path = PCA_DIR / f"pca_summary_{dataset_name}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print("\n요약 저장:", summary_path)

print("\nPCA 데이터셋 저장 완료!")
