import os
import time
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# ==========================================
# 1. 데이터셋 설정
# ==========================================

dataset_name = "Golub"  # Golub, Iris, Madelon

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(project_dir, "data", "processed")

# 데이터셋별 기본 경로
dataset_dir = os.path.join(processed_dir, dataset_name)

data_dir = os.path.join(
    dataset_dir,
    f"{dataset_name}_final"
)


# ==========================================
# 2. 원본 학습 및 테스트 데이터 불러오기
# ==========================================

X_train = pd.read_csv(os.path.join(data_dir, "X_train.csv"))
X_test = pd.read_csv(os.path.join(data_dir, "X_test.csv"))

y_train = pd.read_csv(os.path.join(data_dir, "y_train.csv")).iloc[:, 0]
y_test = pd.read_csv(os.path.join(data_dir, "y_test.csv")).iloc[:, 0]

print("선택한 데이터셋:", dataset_name)
print("학습 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)


# ==========================================
# 3. 실험 조건 설정
# ==========================================

conditions = {
    "Original": None,
    "PCA_80%": 80,
    "PCA_90%": 90,
    "PCA_95%": 95
}


# ==========================================
# 4. 모델 생성 함수
# ==========================================

def create_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=1000,
            random_state=42
        )
    }

    return models


# ==========================================
# 5. 실험 실행
# ==========================================

results = []

for condition_name, percentage in conditions.items():

    print(f"\n========== {condition_name} ==========")

    # PCA 적용 여부에 따라 데이터 선택
    if percentage is None:

        current_X_train = X_train
        current_X_test = X_test

    else:
        print(processed_dir)
        pca_dir = os.path.join(
            project_dir,
            "data",
            "PCA",
            f"{percentage}%",
            dataset_name
        )

        train_path = os.path.join(pca_dir, "X_train_pca.csv")
        test_path = os.path.join(pca_dir, "X_test_pca.csv")

        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError(
                f"{condition_name} PCA 데이터가 없습니다: {pca_dir}"
            )

        current_X_train = pd.read_csv(train_path)
        current_X_test = pd.read_csv(test_path)

    print("학습 데이터 크기:", current_X_train.shape)
    print("테스트 데이터 크기:", current_X_test.shape)

    # 각 조건에서 동일한 모델 설정으로 새 모델 생성
    models = create_models()

    for model_name, model in models.items():
        # ------------------------------
        # 1. 모델 학습 시간 측정
        # ------------------------------

        start_time = time.perf_counter()

        model.fit(current_X_train, y_train)

        training_time = time.perf_counter() - start_time

        # ------------------------------
        # 2. 학습 데이터 예측
        # ------------------------------

        train_pred = model.predict(current_X_train)

        train_accuracy = accuracy_score(
            y_train,
            train_pred
        )

        # ------------------------------
        # 3. 테스트 데이터 예측 시간 측정
        # ------------------------------

        start_time = time.perf_counter()

        y_pred = model.predict(current_X_test)

        inference_time = time.perf_counter() - start_time

        # ------------------------------
        # 4. 테스트 데이터 성능 평가
        # ------------------------------

        accuracy = accuracy_score(y_test, y_pred)

        f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        # ------------------------------
        # 5. 혼동 행렬 계산
        # ------------------------------

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        # ------------------------------
        # 성능 평가
        # ------------------------------

        accuracy = accuracy_score(y_test, y_pred)

        f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        # ------------------------------
        # 결과 저장
        # ------------------------------

        results.append({
            "Dataset": dataset_name,
            "Condition": condition_name,
            "Model": model_name,
            "Feature_Count": current_X_train.shape[1],

            "Train_Accuracy": train_accuracy,
            "Accuracy": accuracy,
            "F1_Score": f1,

            "Training_Time": training_time,
            "Inference_Time": inference_time
        })

        print(f"\n모델: {model_name}")

        print(f"학습 정확도: {train_accuracy:.4f}")
        print(f"테스트 정확도: {accuracy:.4f}")
        print(f"F1-score: {f1:.4f}")

        print(f"학습 시간: {training_time:.6f}초")
        print(f"추론 시간: {inference_time:.6f}초")

        print("혼동 행렬:")
        print(cm)


# ==========================================
# 6. 실험 결과 저장
# ==========================================

result_df = pd.DataFrame(results)

result_dir = os.path.join(
    project_dir,
    "results",
    "csv"
)

os.makedirs(result_dir, exist_ok=True)

result_path = os.path.join(
    result_dir,
    f"{dataset_name}_model_comparison.csv"
)

result_df.to_csv(result_path, index=False)

print("\n========== 전체 실험 결과 ==========")
print(result_df.to_string(index=False))

print("\n결과 저장 완료!")
print("저장 경로:", result_path)
