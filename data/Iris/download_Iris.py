
from pathlib import Path
import pandas as pd
from sklearn.datasets import load_iris

# Iris 데이터셋 불러오기
iris = load_iris(as_frame=True)

# 데이터프레임 생성
data = iris.frame

# 숫자 레이블을 꽃 이름으로 변환
data["label"] = data["target"].map(
    dict(enumerate(iris.target_names))
)

# 기존 숫자 레이블 제거
data = data.drop(columns=["target"])

# 저장 경로 설정
output_path = Path("iris_labeled.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

# CSV 저장
data.to_csv(output_path, index=False)

# 결과 확인
print(data.head())
print("\n데이터 크기:", data.shape)
print("\n클래스별 표본 수:")
print(data["label"].value_counts())

print("\n저장 위치:", output_path)
