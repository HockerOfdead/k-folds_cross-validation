from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("house_data.csv")
df.fillna(0, inplace=True)

print(df.head())
print(df.shape)

X = df.drop(['Price'], axis=1)
y = df['Price']

model = LinearRegression()
folds = 45
scores = []

for i in range(folds):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=i
    )
    
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    scores.append(score)

print(f"Average R² across {folds} folds: {np.mean(scores)}")
