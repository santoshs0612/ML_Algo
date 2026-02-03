import seaborn as sns
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,classification_report

df = sns.load_dataset('iris')
# print(df)
# print(df['species'].unique())
# print(df.isnull().sum())

df = df[df['species']!='setosa']
df['species'].map({'versicolor':0,'virginica':1})

#  split data set 
X = df.iloc[:,:-1]
y= df.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

classifier = LogisticRegression()


parameter={'penalty':['l1','l2','elasticnet'],'C':[1,2,3,4,5,6,10,20,30,40,50],'max_iter':[100,200,300]}


classifier_reg = GridSearchCV(classifier,param_grid=parameter,scoring='accuracy',cv=5)

classifier_reg.fit(X_train,y_train)

print(classifier_reg.best_params_)
print(classifier_reg.best_score_)
##prediction
y_pred=classifier_reg.predict(X_test)
score=accuracy_score(y_pred,y_test)
print(score)
print(classification_report(y_pred,y_test))

##EDA
sns.pairplot(df,hue='species')