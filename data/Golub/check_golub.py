import pandas as pd
import numpy as np

data = pd.read_csv("C:\\Users\cth3k\PycharmProjects\PCA_MachineLearning_Project\data\Golub\golub_labeled.csv")


print(data.head())
print(data["label"].value_counts())

print("\n마지막 5개 열:")
print(data.iloc[:, -5:].head())

print("\n데이터 크기:")
print(data.shape)