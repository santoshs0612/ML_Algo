import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
#https://scikit-learn.org/stable/modules/model_evaluation.html
from sklearn.model_selection import GridSearchCV
df=fetch_california_housing()
# print(df)

#independent features
X=pd.DataFrame(df.data,columns=df.feature_names)
#dependent features
y=df.target
# print(X)
# print(y)

### train test split
X_train, X_test, y_train, y_test = train_test_split(
     X, y, test_size=0.33, random_state=42)


regressor=DecisionTreeRegressor()
regressor.fit(X_train,y_train)
DecisionTreeRegressor()
y_pred=regressor.predict(X_test)
print(y_pred)
score=r2_score(y_pred,y_test)
# print(score)

# ### CV applying 

## Hyperparameter Tunning
parameter={
 'criterion':['squared_error','friedman_mse','absolute_error','poisson'],
  'splitter':['best','random'],
  'max_depth':[1,2,3,4,5,6,7,8,10,11,12],
  'max_features':['auto', 'sqrt', 'log2']
    
}
regressor=DecisionTreeRegressor()

regressorcv=GridSearchCV(regressor,param_grid=parameter,cv=5,scoring='neg_mean_squared_error')
regressorcv.fit(X_train,y_train)

print(regressorcv.best_params_)
{'criterion': 'friedman_mse',
 'max_depth': 5,
 'max_features': 'auto',
 'splitter': 'best'}
y_pred=regressorcv.predict(X_test)
print(r2_score(y_pred,y_test))