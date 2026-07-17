import pandas as pd

df = pd.read_csv("dataset/car data.csv")

print(df.head())

print()

print(df.info())

print()

print(df.describe())

print()

print(df.isnull().sum())