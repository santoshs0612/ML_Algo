import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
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


#  Applying the ridge regression. 


redge_regressor = Ridge()
# redge_regressor.fit(X_train,y_train)


#  Using gridge search cv for validation. 
parameters = {'alpha':[1,2,5,8,10,15,20,30,50,100]}
lassocv = GridSearchCV(redge_regressor,parameters, scoring='neg_mean_squared_error', cv =5)

# print(mse)

lassocv.fit(X_train,y_train)
print(lassocv.best_estimator_)
print(lassocv.best_score_)
lasso_pred = lassocv.predict(X_test)
print(lasso_pred)

sns.histplot(lasso_pred-y_test)
plt.show()