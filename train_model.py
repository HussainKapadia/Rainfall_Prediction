import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

df = pd.read_csv("data/usa_rain_prediction_dataset_2024_2025.csv")

df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

df = df.drop(columns = ['Date'], axis=1, inplace=True)

df = pd.get_dummies(
    df,
    columns=['Location'],
    dtype=int
)

x = df.drop("Rain Tomorrow", axis=1)
y = df["Rain Tomorrow"]

x_train, x_test, y_train, y_test = train_test_split(
    x, 
    y, 
    test_size = 0.2, 
    random_state = 42
)

scaler = StandardScaler()

scaled_x_train = scaler.fit_transform(x_train)
scaled_x_test = scaler.transform(x_test)

models = {
    
    "Logistic Regression" : (
        LogisticRegression(),
        True
    ),

    "KNN Classifier": (
        KNeighborsClassifier(),
        True
    ),

    "SVM Classifier": (
        SVC(),
        True
    ),

    ""
}