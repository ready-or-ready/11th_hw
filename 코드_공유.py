# 라이브러리 및 데이터 불러오기
!pip install xgboost
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.
df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
df['target'] = wine.target
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

####### A 작업자 작업 수행 #######
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import export_graphviz
import seaborn as sns

clf = DecisionTreeClassifier(criterion='entropy')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n Accuracy:", accuracy)
print("\n Classification Report", classification_report(y_test, y_pred))

#하이퍼파라미터 튜닝
param_grid = {
    "criterion" : ['gini', 'entropy'],
    "max_depth" : [2, 5],
    "min_samples_split" : [2,10],
    "min_samples_leaf" : [1, 2, 4]
}

clf_grid = DecisionTreeClassifier(random_state=42)
grid_search = GridSearchCV(clf_grid, param_grid, cv=5)
grid_search.fit(X_train, y_train)

print("Best Hyper-parameter", grid_search.best_params_)
print("Best Score", grid_search.best_score_)

best_model = grid_search.best_estimator_
y_pred_grid = best_model.predict(X_test)
accuracy_grid = accuracy_score(y_test, y_pred_grid)
print('Accuracy Grid :', accuracy_grid)

# feature importance 시각화
importances = best_model.feature_importances_
plt.figure(figsize=(20, 6))
plt.bar(range(len(importances)), importances, width = 0.3)
plt.xlabel('Feature')
plt.ylabel('Importances')
plt.title('Feature Importances')
plt.xticks(range(len(importances)), X.columns, rotation=45) # 숫자 위치, 실체 피처 이름 교체
plt.show()

####### B 작업자 작업 수행 #######
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
import numpy as np

# 데이터 전처리
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 클래스 레이블 확인
unique_labels = np.unique(y)
print(unique_labels)

# 레이블 인코딩: 숫자로 변환
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# XGboost 모델 생성 및 학습
xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train_encoded)
xgb_y_pred_encoded = xgb_model.predict(X_test)
y_pred = label_encoder.inverse_transform(xgb_y_pred_encoded)

print(classification_report(y_test, y_pred))

import pprint
pprint.pprint(xgb_model.get_params())

params = {
    "max_depth" : [3, 5, 7, 9, 15], 
    "learning_rate" : [0.1, 0.01, 0.001],
    "n_estimators" : [50, 100, 200, 300]
}

# 하이퍼파라미터 최적화
grid_search = GridSearchCV(estimator=xgb_model, param_grid=params, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train_encoded)
print("Best parameters:", grid_search.best_params_)
print("Best accuracy:" , grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred_encoded = best_model.predict(X_test)
y_pred = label_encoder.inverse_transform(y_pred_encoded)

print(classification_report(y_test, y_pred))

# feature importance 시각화
importances = best_model.feature_importances_

plt.figure(figsize= (20,12))
plt.bar(range(len(importances)), importances, width= 0.3)
plt.xlabel('Feature')
plt.ylabel('importance')
plt.title('Feature Importance')
plt.xticks(range(len(importances)), X.columns, rotation =45)
plt.show()

