import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay,accuracy_score
from sklearn.model_selection import train_test_split

data=pd.read_csv("Downloads\\data-selected-columns.csv")
data=data.drop(columns="id")

X=data[['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave points_mean']]
y=data[['diagnosis']]
X=StandardScaler().fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
#Decisiontree
dt=DecisionTreeClassifier(max_depth=5).fit(X_train,y_train)
yhat1=dt.predict(X_test)
cm=confusion_matrix(y_test,yhat1)
dis=ConfusionMatrixDisplay(confusion_matrix=cm)
dis.plot()
plt.show()
print(f"Decisiontree result:{accuracy_score(y_test,yhat1)},{classification_report(y_test,yhat1)}")

#knn
knn=KNeighborsClassifier(n_neighbors=8).fit(X_train,y_train)
yhat2=knn.predict(X_test)
print(f"knn result:{accuracy_score(y_test,yhat2)},{classification_report(y_test,yhat2)}")



#LogisticRegression

lr=LogisticRegression(C=0.01,random_state=42,solver='liblinear').fit(X_train,y_train)
yhat3=lr.predict(X_test)
cm=confusion_matrix(y_test,yhat3)
cd=ConfusionMatrixDisplay(confusion_matrix=cm)
cd.plot()
plt.show()
print(f"LogisticRegression result:{accuracy_score(y_test,yhat3)},{classification_report(y_test,yhat3)}")

