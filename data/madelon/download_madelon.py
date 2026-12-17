
from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
import zipfile
import pandas as pd

# UCI 공식 데이터 다운로드
url = "https://archive.ics.uci.edu/static/public/171/madelon.zip"

print("데이터 다운로드 중...")
response = urlopen(url)
zip_file = zipfile.ZipFile(BytesIO(response.read()))

# ZIP 내부에서 파일 찾기
def read_file(filename):
    matches = [
        name for name in zip_file.namelist()
        if name.lower().endswith(filename.lower())
    ]

    if not matches:
        raise FileNotFoundError(f"{filename} 파일을 찾을 수 없습니다.")

    return pd.read_csv(
        zip_file.open(matches[0]),
        sep=r"\s+",
        header=None
    )

# 학습 데이터
X_train = read_file("madelon_train.data")
y_train = read_file("madelon_train.labels").iloc[:, 0]

# 검증 데이터
X_valid = read_file("madelon_valid.data")
y_valid = read_file("madelon_valid.labels").iloc[:, 0]

# 학습 및 검증 데이터 결합
X = pd.concat([X_train, X_valid], ignore_index=True)
y = pd.concat([y_train, y_valid], ignore_index=True)

# 열 이름 설정
X.columns = [f"feature_{i+1}" for i in range(X.shape[1])]

# 레이블 추가
data = X.copy()
data["label"] = y

# CSV 저장
output_path = Path("madelon_labeled.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

data.to_csv(output_path, index=False)

# 결과 확인
print("\n데이터 크기:", data.shape)
print("\n레이블별 표본 수:")
print(data["label"].value_counts())
print("\n결측치:", data.isnull().sum().sum())
print("\n저장 위치:", output_path)

