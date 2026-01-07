import numpy as np
import random
import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(test_size=0.2, random_state=42):
    np.random.seed(random_state)
    random.seed(random_state)

    # Load local California Housing dataset (NO INTERNET)
    df = pd.read_csv("/app/data/california_housing.csv")

    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    # One-hot encode categorical column
    X = pd.get_dummies(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X.values,
        y.values,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test
