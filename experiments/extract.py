
import os
import time
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# ==========================================
# 1. 데이터셋 및 분할 방식 설정
# ==========================================

dataset_name = "Golub"  # Golub, Iris, Madelon

# "random" 또는 "official"
split_type = "official"

# 반복 횟수
repeat_count = 20

# 반복 실험의 시드
random_seeds = list(range(1, repeat_count + 1))

project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

processed_dir = os.path.join(
    project_dir,
    "data",
    "processed"
)


# ==========================================
# 2. 데이터 경로 설정
# ==========================================

if split_type == "random":

    data_dir = os.path.join(
        processed_dir,
        dataset_name,
        f"{dataset_name}_final"
    )

    pca_dataset_name = dataset_name

elif split_type == "official":

    data_dir = os.path.join(
        processed_dir,
        dataset_name,
        f"{dataset_name}_official_final"
    )

    pca_dataset_name = f"{dataset_name}_official"

else:

    raise ValueError(
        "split_type은 random 또는 official이어야 합니다."
    )


# ==========================================
# 3. 원본 데이터 불러오기
# ==========================================

X_train_path = os.path.join(data_dir, "X_train.csv")
X_test_path = os.path.join(data_dir, "X_test.csv")

y_train_path = os.path.join(data_dir, "y_train.csv")
y_test_path = os.path.join(data_dir, "y_test.csv")

for path in [
    X_train_path,
    X_test_path,
    y_train_path,
    y_test_path
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"데이터 파일을 찾을 수 없습니다: {path}"
        )


X_train = pd.read_csv(X_train_path)
X_test = pd.read_csv(X_test_path)

y_train = pd.read_csv(y_train_path).iloc[:, 0]
y_test = pd.read_csv(y_test_path).iloc[:, 0]


print("선택한 데이터셋:", dataset_name)
print("데이터 분할 방식:", split_type)

print("학습 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)

print("학습 레이블:", y_train.shape)
print("테스트 레이블:", y_test.shape)


# ==========================================
# 4. 데이터 구조 검증
# ==========================================

if X_train.shape[0] != len(y_train):
    raise ValueError("학습 데이터와 레이블의 개수가 다릅니다.")

if X_test.shape[0] != len(y_test):
    raise ValueError("테스트 데이터와 레이블의 개수가 다릅니다.")

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("학습 데이터와 테스트 데이터의 특성 구조가 다릅니다.")

if X_train.isnull().values.any() or X_test.isnull().values.any():
    raise ValueError("결측값이 존재합니다.")


# ==========================================
# 5. 실험 조건 설정
# ==========================================

conditions = {
    "Original": None,
    "PCA_80%": 80,
    "PCA_90%": 90,
    "PCA_95%": 95
}


# ==========================================
# 6. 모델 생성 함수
# ==========================================

def create_models(seed):

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=seed
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=1000,
            random_state=seed
        )
    }

    return models


# ==========================================
# 7. 반복 실험 실행
# ==========================================

all_results = []

for condition_name, percentage in conditions.items():

    print(f"\n========== {condition_name} ==========")

    # --------------------------------------
    # PCA 적용 여부에 따른 데이터 선택
    # --------------------------------------

    if percentage is None:

        current_X_train = X_train
        current_X_test = X_test

    else:

        pca_dir = os.path.join(
            project_dir,
            "data",
            "PCA",
            f"{percentage}%",
            pca_dataset_name
        )

        train_path = os.path.join(
            pca_dir,
            "X_train_pca.csv"
        )

        test_path = os.path.join(
            pca_dir,
            "X_test_pca.csv"
        )

        if not os.path.exists(train_path):
            raise FileNotFoundError(
                f"PCA 학습 데이터가 없습니다: {train_path}"
            )

        if not os.path.exists(test_path):
            raise FileNotFoundError(
                f"PCA 테스트 데이터가 없습니다: {test_path}"
            )

        current_X_train = pd.read_csv(train_path)
        current_X_test = pd.read_csv(test_path)


    # --------------------------------------
    # 데이터 크기 검증
    # --------------------------------------

    if current_X_train.shape[0] != len(y_train):
        raise ValueError(
            f"{condition_name}: 학습 표본 수가 일치하지 않습니다."
        )

    if current_X_test.shape[0] != len(y_test):
        raise ValueError(
            f"{condition_name}: 테스트 표본 수가 일치하지 않습니다."
        )

    if current_X_train.shape[1] != current_X_test.shape[1]:
        raise ValueError(
            f"{condition_name}: 학습·테스트 특성 개수가 다릅니다."
        )


    print("학습 데이터 크기:", current_X_train.shape)
    print("테스트 데이터 크기:", current_X_test.shape)


    # --------------------------------------
    # 반복 학습 및 평가
    # --------------------------------------

    for model_name in [
        "Logistic Regression",
        "KNN",
        "MLP"
    ]:

        print(f"\n모델: {model_name}")

        for repeat, seed in enumerate(random_seeds, start=1):

            models = create_models(seed)
            model = models[model_name]


            # 1. 학습 시간 측정

            start_time = time.perf_counter()

            model.fit(
                current_X_train,
                y_train
            )

            training_time = time.perf_counter() - start_time


            # 2. 학습 데이터 예측

            train_pred = model.predict(current_X_train)

            train_accuracy = accuracy_score(
                y_train,
                train_pred
            )


            # 3. 테스트 데이터 예측 시간 측정

            start_time = time.perf_counter()

            y_pred = model.predict(current_X_test)

            inference_time = time.perf_counter() - start_time


            # 4. 테스트 성능 평가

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


            # 5. 혼동 행렬

            cm = confusion_matrix(
                y_test,
                y_pred
            )


            # 6. 개별 반복 결과 저장

            all_results.append({

                "Dataset": dataset_name,
                "Split_Type": split_type,

                "Condition": condition_name,
                "Model": model_name,

                "Repeat": repeat,
                "Random_State": seed,

                "Feature_Count": current_X_train.shape[1],

                "Train_Accuracy": train_accuracy,
                "Accuracy": accuracy,
                "F1_Score": f1,

                "Training_Time": training_time,
                "Inference_Time": inference_time

            })


            print(
                f"  {repeat:02d}/{repeat_count}회 완료 | "
                f"Accuracy: {accuracy:.4f} | "
                f"F1: {f1:.4f} | "
                f"Training: {training_time:.6f}초"
            )


# ==========================================
# 8. 개별 반복 결과 정리
# ==========================================

raw_result_df = pd.DataFrame(all_results)


# ==========================================
# 9. 평균 및 표준편차 계산
# ==========================================

metric_columns = [
    "Train_Accuracy",
    "Accuracy",
    "F1_Score",
    "Training_Time",
    "Inference_Time"
]

group_columns = [
    "Dataset",
    "Split_Type",
    "Condition",
    "Model",
    "Feature_Count"
]

summary_result_df = raw_result_df.groupby(
    group_columns
)[metric_columns].agg(
    ["mean", "std"]
).reset_index()


# 다중 열 이름 정리

summary_result_df.columns = [

    "_".join(
        str(part)
        for part in column
        if part != ""
    ).rstrip("_")

    if isinstance(column, tuple)

    else column

    for column in summary_result_df.columns

]


# ==========================================
# 10. 결과 저장
# ==========================================

result_dir = os.path.join(
    project_dir,
    "results",
    "csv"
)

os.makedirs(
    result_dir,
    exist_ok=True
)


# 평균 및 표준편차 결과

summary_path = os.path.join(
    result_dir,
    f"{dataset_name}_{split_type}_model_comparison.csv"
)

summary_result_df.to_csv(
    summary_path,
    index=False
)


# 개별 반복 결과

raw_path = os.path.join(
    result_dir,
    f"{dataset_name}_{split_type}_model_comparison_raw.csv"
)

raw_result_df.to_csv(
    raw_path,
    index=False
)


# ==========================================
# 11. 결과 출력
# ==========================================

print("\n========== 반복 실험 평균 및 표준편차 ==========")

print(
    summary_result_df.to_string(index=False)
)

print("\n========== 결과 저장 완료 ==========")

print("평균 및 표준편차:", summary_path)
print("개별 반복 결과:", raw_path)

print(f"\n총 반복 횟수: {repeat_count}회")
print(f"총 모델 학습 횟수: {len(all_results)}회")
