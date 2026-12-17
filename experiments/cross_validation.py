
import os
import time
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier


# ==========================================
# 1. 프로젝트 경로 설정
# ==========================================

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(
    project_dir,
    "data", "processed", "Golub", "Golub_final",
    "golub_processed.csv"
)

result_dir = os.path.join(project_dir, "results", "csv")
os.makedirs(result_dir, exist_ok=True)


# ==========================================
# 2. 데이터 불러오기
# ==========================================

data = pd.read_csv(data_path)

X = data.drop(columns=["label"])
y = data["label"]

print("전체 데이터 크기:", X.shape)
print("\n전체 레이블 분포:")
print(y.value_counts())


# ==========================================
# 3. 기존 실험과 동일하게 학습 데이터 분리
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n교차검증에 사용할 학습 데이터:", X_train.shape)
print("별도 테스트 데이터:", X_test.shape)


# ==========================================
# 4. 교차검증 설정
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 5. 머신러닝 모델 설정
# ==========================================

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


# ==========================================
# 6. 교차검증 실행
# ==========================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    # 각 Fold마다 정규화와 모델 학습을 새로 수행
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    start_time = time.perf_counter()

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1_macro": "f1_macro"
        },
        return_train_score=True,
        n_jobs=1
    )

    total_time = time.perf_counter() - start_time

    # Fold별 결과 출력
    for i in range(5):

        print(
            f"Fold {i + 1}: "
            f"Train Accuracy = {scores['train_accuracy'][i]:.4f}, "
            f"Validation Accuracy = {scores['test_accuracy'][i]:.4f}, "
            f"Validation F1 = {scores['test_f1_macro'][i]:.4f}"
        )

    # 평균 및 표준편차
    accuracy_mean = scores["test_accuracy"].mean()
    accuracy_std = scores["test_accuracy"].std()

    f1_mean = scores["test_f1_macro"].mean()
    f1_std = scores["test_f1_macro"].std()

    print("\n평균 검증 정확도:", round(accuracy_mean, 4))
    print("정확도 표준편차:", round(accuracy_std, 4))

    print("평균 검증 F1-score:", round(f1_mean, 4))
    print("F1-score 표준편차:", round(f1_std, 4))

    print("전체 교차검증 소요 시간:", round(total_time, 4), "초")

    results.append({
        "Dataset": "Golub",
        "Condition": "Original",
        "Model": model_name,
        "Fold_Count": 5,
        "Accuracy_Mean": accuracy_mean,
        "Accuracy_Std": accuracy_std,
        "F1_Macro_Mean": f1_mean,
        "F1_Macro_Std": f1_std,
        "CV_Total_Time": total_time
    })


# ==========================================
# 7. 결과 저장
# ==========================================

result_df = pd.DataFrame(results)

save_path = os.path.join(
    result_dir,
    "Golub_original_5fold_cv.csv"
)

result_df.to_csv(save_path, index=False)

print("\n" + "=" * 50)
print("최종 교차검증 결과")
print("=" * 50)

print(result_df.to_string(index=False))

print("\n결과 저장 완료:", save_path)
