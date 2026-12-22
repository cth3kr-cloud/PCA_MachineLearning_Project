
import os

# ==========================================
# 1. CPU 연산 스레드 수 제한
# ==========================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MKL_DYNAMIC"] = "FALSE"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# ==========================================
# 2. P-core만 사용하도록 설정
# ==========================================

from cpu_config import set_p_core

set_p_core()


# ==========================================
# 3. 라이브러리 import
# ==========================================

import time
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore", category=UserWarning)


# =====================================================
# 4. 기본 설정
# =====================================================

repeat_count = 50
random_seeds = list(range(1, repeat_count + 1))

pca_percentages = [80, 90, 95]

dataset_names = ["Golub", "Madelon", "Iris"]

model_seed = 42


# 프로젝트 최상위 경로
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# 결과 저장 경로
result_dir = os.path.join(
    project_dir,
    "results",
    "csv",
    "repeated_split"
)

os.makedirs(result_dir, exist_ok=True)


# =====================================================
# 5. 원본 데이터 경로 설정
# =====================================================

dataset_paths = {

    "Golub": os.path.join(
        project_dir,
        "data", "raw", "Golub",
        "golub_labeled.csv"
    ),

    "Madelon": os.path.join(
        project_dir,
        "data", "raw", "madelon",
        "madelon_labeled.csv"
    ),

    "Iris": os.path.join(
        project_dir,
        "data", "raw", "Iris",
        "iris_labeled.csv"
    )

}


# =====================================================
# 6. 모델 학습 및 시간 측정 함수
# =====================================================

def fit_model(model, X_train, y_train):

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = time.perf_counter() - start_time

    return training_time


# =====================================================
# 7. 모델 생성 함수
# =====================================================

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=model_seed
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=1
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=1000,
            random_state=model_seed
        )

    }

    return models


# =====================================================
# 8. 데이터 불러오기
# =====================================================

def load_dataset(dataset_name):

    file_path = dataset_paths[dataset_name]

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"데이터 파일을 찾을 수 없습니다: {file_path}"
        )

    df = pd.read_csv(file_path)

    # 불필요한 인덱스 열 제거
    df = df.loc[
        :,
        ~df.columns.astype(str).str.startswith("Unnamed")
    ]

    # 마지막 열을 레이블로 사용
    X = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1].copy()

    # Golub 데이터셋의 AFFX 특성 제거
    if dataset_name == "Golub":

        original_feature_count = X.shape[1]

        affx_columns = [
            column for column in X.columns
            if str(column).upper().startswith("AFFX")
        ]

        X = X.drop(columns=affx_columns)

        removed_count = (
            original_feature_count - X.shape[1]
        )

        print(f"제거된 AFFX 특성 수: {removed_count}")

    # 특성 데이터 숫자형 변환
    X = X.apply(pd.to_numeric, errors="raise")

    if X.isnull().any().any() or y.isnull().any():

        raise ValueError(
            f"{dataset_name}: 결측값이 존재합니다."
        )

    print(f"\n[{dataset_name} 데이터 확인]")
    print("표본 수:", len(X))
    print("특성 수:", X.shape[1])
    print("클래스 분포:")
    print(y.value_counts())

    return X, y


# =====================================================
# 9. 워밍업 함수
# =====================================================

def warmup_dataset(X, y):

    print("\n[워밍업 시작]")

    # 본실험과 다른 분할 시드 사용
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y
    )

    # StandardScaler 워밍업
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Original 조건
    warmup_conditions = [
        (X_train_scaled, X_test_scaled)
    ]

    # PCA 조건 워밍업
    for percentage in pca_percentages:

        pca = PCA(
            n_components=percentage / 100,
            svd_solver="full"
        )

        X_train_pca = pca.fit_transform(
            X_train_scaled
        )

        X_test_pca = pca.transform(
            X_test_scaled
        )

        warmup_conditions.append(
            (X_train_pca, X_test_pca)
        )

    # 모든 조건에서 모델 워밍업
    for X_train_condition, X_test_condition in warmup_conditions:

        models = create_models()

        for model_name, model in models.items():

            # 모델 학습
            model.fit(
                X_train_condition,
                y_train
            )

            # 테스트 데이터 추론
            model.predict(
                X_test_condition
            )

            # 훈련 데이터 추론
            model.predict(
                X_train_condition
            )

    print("[워밍업 완료]")


# =====================================================
# 10. 반복 실험
# =====================================================

all_results = []

# 모델 실행 순서 무작위화
order_rng = np.random.default_rng(2026)


for dataset_name in dataset_names:

    print("\n" + "=" * 60)
    print(f"데이터셋: {dataset_name}")
    print("=" * 60)

    X, y = load_dataset(dataset_name)

    # ---------------------------------------------
    # 워밍업 실행
    # 시간 측정 및 CSV 기록 제외
    # ---------------------------------------------

    warmup_dataset(X, y)

    # ---------------------------------------------
    # 본실험 시작
    # ---------------------------------------------

    for seed in random_seeds:

        print(f"\n[{dataset_name}] 분할 시드: {seed}")

        # -------------------------------------------------
        # 10-1. 데이터 분할
        # -------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=seed,
            stratify=y
        )

        # -------------------------------------------------
        # 10-2. StandardScaler
        # -------------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        # -------------------------------------------------
        # 10-3. 원본 데이터 조건
        # -------------------------------------------------

        conditions = {

            "Original": (
                X_train_scaled,
                X_test_scaled,
                0.0,
                0.0
            )

        }

        # -------------------------------------------------
        # 10-4. PCA 조건별 학습 및 변환 시간 측정
        # -------------------------------------------------

        shuffled_pca_percentages = pca_percentages.copy()

        order_rng.shuffle(shuffled_pca_percentages)

        for percentage in shuffled_pca_percentages:

            pca = PCA(
                n_components=percentage / 100,
                svd_solver="full"
            )

            # PCA 훈련 데이터 학습 및 변환 시간
            start_time = time.perf_counter()

            X_train_pca = pca.fit_transform(
                X_train_scaled
            )

            pca_train_time = (
                time.perf_counter() - start_time
            )

            # PCA 테스트 데이터 변환 시간
            start_time = time.perf_counter()

            X_test_pca = pca.transform(
                X_test_scaled
            )

            pca_test_time = (
                time.perf_counter() - start_time
            )

            conditions[f"PCA_{percentage}%"] = (
                X_train_pca,
                X_test_pca,
                pca_train_time,
                pca_test_time
            )

        # -------------------------------------------------
        # 10-5. 모델별 학습 및 평가
        # -------------------------------------------------

        condition_items = list(conditions.items())

        # 조건 실행 순서 무작위화
        order_rng.shuffle(condition_items)

        for condition_name, data in condition_items:

            (
                X_train_condition,
                X_test_condition,
                pca_train_time,
                pca_test_time
            ) = data

            feature_count = X_train_condition.shape[1]

            models = create_models()

            model_items = list(models.items())

            # 모델 실행 순서 무작위화
            order_rng.shuffle(model_items)

            for model_name, model in model_items:

                # -----------------------------------------
                # 모델 학습 및 학습 시간 측정
                # -----------------------------------------

                training_time = fit_model(
                    model,
                    X_train_condition,
                    y_train
                )

                # -----------------------------------------
                # 실제 학습 반복 횟수
                # -----------------------------------------

                if isinstance(model, MLPClassifier):

                    training_iterations = model.n_iter_

                else:

                    training_iterations = np.nan

                # -----------------------------------------
                # 추론 시간 측정
                # -----------------------------------------

                start_time = time.perf_counter()

                y_pred = model.predict(
                    X_test_condition
                )

                inference_time = (
                    time.perf_counter() - start_time
                )

                # -----------------------------------------
                # 평가 지표 계산
                # -----------------------------------------

                train_pred = model.predict(
                    X_train_condition
                )

                train_accuracy = accuracy_score(
                    y_train,
                    train_pred
                )

                accuracy = accuracy_score(
                    y_test,
                    y_pred
                )

                f1 = f1_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                )

                # -----------------------------------------
                # 결과 저장
                # -----------------------------------------

                result = {

                    "Dataset": dataset_name,

                    "Split_Seed": seed,

                    "Condition": condition_name,

                    "Model": model_name,

                    "Train_Samples": len(X_train),

                    "Test_Samples": len(X_test),

                    "Feature_Count": feature_count,

                    "Train_Accuracy": train_accuracy,

                    "Accuracy": accuracy,

                    "F1_Score": f1,

                    "PCA_Train_Time": pca_train_time,

                    "PCA_Test_Time": pca_test_time,

                    "Training_Time": training_time,

                    "Inference_Time": inference_time,

                    "Training_Iterations": training_iterations

                }

                all_results.append(result)

                print(
                    f"{condition_name:10s} | "
                    f"{model_name:22s} | "
                    f"Accuracy: {accuracy:.4f} | "
                    f"F1: {f1:.4f} | "
                    f"Features: {feature_count} | "
                    f"Training Time: {training_time:.6f}s"
                )


# =====================================================
# 11. 원본 반복 실험 결과 저장
# =====================================================

raw_df = pd.DataFrame(all_results)

raw_path = os.path.join(
    result_dir,
    "repeated_split_raw_v4.csv"
)

raw_df.to_csv(
    raw_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 12. 평균 및 표준편차 계산
# =====================================================

group_columns = [
    "Dataset",
    "Condition",
    "Model"
]

summary_df = raw_df.groupby(
    group_columns
).agg(

    {
        "Feature_Count": "mean",

        "Train_Accuracy": ["mean", "std"],

        "Accuracy": ["mean", "std"],

        "F1_Score": ["mean", "std"],

        "PCA_Train_Time": ["mean", "std"],

        "PCA_Test_Time": ["mean", "std"],

        "Training_Time": ["mean", "std"],

        "Inference_Time": ["mean", "std"],

        "Training_Iterations": ["mean", "std"]

    }

).reset_index()


# 다중 인덱스 열 이름 정리
summary_df.columns = [

    "_".join(
        str(item) for item in column if item != ""
    ).rstrip("_")

    if isinstance(column, tuple)

    else column

    for column in summary_df.columns

]


# 열 이름 정리
summary_df = summary_df.rename(

    columns={

        "Feature_Count_mean": "Feature_Count"

    }

)


# =====================================================
# 13. 요약 결과 저장
# =====================================================

summary_path = os.path.join(
    result_dir,
    "repeated_split_summary_v4.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 14. 실험 완료
# =====================================================

print("\n" + "=" * 60)
print("모든 반복 실험이 완료되었습니다.")
print("=" * 60)

print("\n원본 결과:")
print(raw_path)

print("\n요약 결과:")
print(summary_path)

print("\n실험 결과 개수:", len(raw_df))

print("\n요약 결과:")
print(summary_df.to_string(index=False))
