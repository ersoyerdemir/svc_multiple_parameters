import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL.GimpGradientFile import linear
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix,classification_report



df = pd.read_csv('9-loan_risk_svm.csv')
#print(df.head())
#print(df.isnull().sum())
#print(df.describe())
#print(df.tail())

#sns.scatterplot(x =df["credit_score_fluctuation"], y=df["recent_transaction_volume"],hue=df["loan_risk"])
#plt.show()
X = df.drop('loan_risk', axis = 1)
y = df['loan_risk']
X_train, X_test ,y_trian ,y_test = train_test_split(X,y,test_size = 0.25,random_state = 15)
linear=SVC(kernel='linear')
linear.fit(X_train,y_trian)
pred = linear.predict(X_test)
print(classification_report(y_test,pred))
print(confusion_matrix(y_test,pred))

rbf=SVC(kernel='rbf')
rbf.fit(X_train,y_trian)
pred2 = rbf.predict(X_test)
print(classification_report(y_test,pred2))
print(confusion_matrix(y_test,pred2))

poly=SVC(kernel='poly')
poly.fit(X_train,y_trian)
pred3 = poly.predict(X_test)
print(classification_report(y_test,pred3))
print(confusion_matrix(y_test,pred3))

sigmoid=SVC(kernel='sigmoid')
sigmoid.fit(X_train,y_trian)
pred4 = sigmoid.predict(X_test)
print(classification_report(y_test,pred4))
print(confusion_matrix(y_test,pred4))