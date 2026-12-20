
import os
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
# 1. 기본 설정
# =====================================================

repeat_count = 50
random_seeds = list(range(1, repeat_count + 1))

pca_percentages = [80, 90, 95]

dataset_names = ["Golub", "Madelon", "Iris"]

# 모델 초기화 시드 고정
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
# 2. 원본 데이터 경로 설정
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
# 3. 모델 생성 함수
# =====================================================

def create_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=model_seed
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=1000,
            random_state=model_seed
        )
    }

    return models


# =====================================================
# 4. 데이터 불러오기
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
# 5. 반복 실험
# =====================================================

all_results = []

for dataset_name in dataset_names:

    print("\n" + "=" * 60)
    print(f"데이터셋: {dataset_name}")
    print("=" * 60)

    X, y = load_dataset(dataset_name)

    for seed in random_seeds:

        print(f"\n[{dataset_name}] 분할 시드: {seed}")

        # -------------------------------------------------
        # 5-1. 데이터 분할
        # -------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=seed,
            stratify=y
        )

        # -------------------------------------------------
        # 5-2. StandardScaler
        # -------------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        # -------------------------------------------------
        # 5-3. 원본 데이터 조건
        # -------------------------------------------------

        conditions = {
            "Original": (
                X_train_scaled,
                X_test_scaled
            )
        }


        # -------------------------------------------------
        # 5-4. PCA 조건별 새롭게 학습 및 변환
        # -------------------------------------------------

        conditions = {
            "Original": (
                X_train_scaled,
                X_test_scaled,
                0.0
            )
        }

        for percentage in pca_percentages:

            pca = PCA(
                n_components=percentage / 100,
                svd_solver="full"
            )

            # PCA 수행 시간 측정 시작
            pca_start_time = time.perf_counter()

            X_train_pca = pca.fit_transform(
                X_train_scaled
            )

            X_test_pca = pca.transform(
                X_test_scaled
            )

            pca_time = (
                time.perf_counter() - pca_start_time
            )

            conditions[f"PCA_{percentage}%"] = (
                X_train_pca,
                X_test_pca,
                pca_time
            )

        # -------------------------------------------------
        # 5-5. 모델별 학습 및 평가
        # -------------------------------------------------

        for condition_name, data in conditions.items():

            X_train_condition, X_test_condition, pca_time = data

            feature_count = X_train_condition.shape[1]

            models = create_models()

            for model_name, model in models.items():

                # 학습 시간 측정
                start_time = time.perf_counter()

                model.fit(
                    X_train_condition,
                    y_train
                )

                training_time = (
                    time.perf_counter() - start_time
                )

                # 추론 시간 측정
                start_time = time.perf_counter()

                y_pred = model.predict(
                    X_test_condition
                )

                inference_time = (
                    time.perf_counter() - start_time
                )

                # 평가 지표 계산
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

                # 결과 저장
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

                    "PCA_Time": pca_time,
                    "Training_Time": training_time,
                    "Inference_Time": inference_time
                }

                all_results.append(result)

                print(
                    f"{condition_name:10s} | "
                    f"{model_name:22s} | "
                    f"Accuracy: {accuracy:.4f} | "
                    f"F1: {f1:.4f} | "
                    f"Features: {feature_count}"
                )


# =====================================================
# 6. 원본 반복 실험 결과 저장
# =====================================================

raw_df = pd.DataFrame(all_results)

raw_path = os.path.join(
    result_dir,
    "repeated_split_raw.csv"
)

raw_df.to_csv(
    raw_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 7. 평균 및 표준편차 계산
# =====================================================

group_columns = [
    "Dataset",
    "Condition",
    "Model"
]

metric_columns = [
    "Train_Accuracy",
    "Accuracy",
    "F1_Score",
    "Training_Time",
    "Inference_Time"
]

summary_df = raw_df.groupby(
    group_columns
).agg(
    {
        "Feature_Count": "mean",

        "Train_Accuracy": ["mean", "std"],
        "Accuracy": ["mean", "std"],
        "F1_Score": ["mean", "std"],

        "PCA_Time": ["mean", "std"],
        "Training_Time": ["mean", "std"],
        "Inference_Time": ["mean", "std"]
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
        "Feature_Count_mean": "Feature_Count",

        "Train_Accuracy_mean": "Train_Accuracy_mean",
        "Train_Accuracy_std": "Train_Accuracy_std",

        "Accuracy_mean": "Accuracy_mean",
        "Accuracy_std": "Accuracy_std",

        "F1_Score_mean": "F1_Score_mean",
        "F1_Score_std": "F1_Score_std",

        "Training_Time_mean": "Training_Time_mean",
        "Training_Time_std": "Training_Time_std",

        "Inference_Time_mean": "Inference_Time_mean",
        "Inference_Time_std": "Inference_Time_std"
    }
)


# =====================================================
# 8. 요약 결과 저장
# =====================================================

summary_path = os.path.join(
    result_dir,
    "repeated_split_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 9. 실험 완료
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
