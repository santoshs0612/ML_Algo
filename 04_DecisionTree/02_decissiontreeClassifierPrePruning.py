import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import accuracy_score,classification_report
from sklearn.model_selection import GridSearchCV
iris=load_iris()
df=sns.load_dataset('iris')
# print(df.head())

#independent feature and dependent features
X=df.iloc[:,:-1]
y=iris.target
# print(y)
### train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

## Preprunning
parameter={
 'criterion':['gini','entropy','log_loss'],
  'splitter':['best','random'],
  'max_depth':[1,2,3,4,5],
  'max_features':['auto', 'sqrt', 'log2']   
}
treemodel=DecisionTreeClassifier()
cv=GridSearchCV(treemodel,param_grid=parameter,cv=5,scoring='accuracy')
cv.fit(X_train,y_train)
print(cv.best_params_)
#prediction
y_pred=cv.predict(X_test)

score = accuracy_score(y_pred,y_test)
print(score)
print(classification_report(y_pred,y_test))