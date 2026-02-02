import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
import seaborn as sns


df = fetch_california_housing()   
# print(df)
dataset = pd.DataFrame(df.data)
# print(dataset)

dataset.columns = df.feature_names
# print(dataset.head())

# Dataset segeregation Indepenedent and dependent

X = dataset
y = df.target
# print(y)

# Deviding ddata into train and test 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, shuffle=True)   

#  Standarization of data

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#  Applying the linear regression. 

regression = LinearRegression()

regression.fit(X_train,y_train)

mse = cross_val_score(regression,X_train,y_train, scoring='neg_mean_squared_error', cv =10)

# print(mse)

reg_pred = regression.predict(X_test)
print(reg_pred)

sns.histplot(reg_pred-y_test)
plt.show()