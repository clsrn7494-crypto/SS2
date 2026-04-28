# 라이브러리 및 데이터 불러오기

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

''' 코드 작성 바랍니다 '''
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

X = df.drop('target', axis=1)
y = df['target']

# 데이터 분할 (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

####### A 작업자 작업 수행 #######

''' 코드 작성 바랍니다 '''
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV # 누락 방지

dt = DecisionTreeClassifier(random_state=42)

# 주의: 여기서는 A 작업자 초기 설정값만 넣습니다!
dt_params = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5],        # 2, 5에서 [2, 3, 4, 5]로 확장
    'min_samples_split': [2, 5, 10],  # 2, 10에서 [2, 5, 10]로 확장
    'min_samples_leaf': [1, 2, 4]
}

dt_grid = GridSearchCV(dt, dt_params, cv=5, scoring='accuracy')
dt_grid.fit(X_train, y_train)
best_dt = dt_grid.best_estimator_  # 최종 모델



####### B 작업자 작업 수행 #######

''' 코드 작성 바랍니다 '''

# 1. 모델 및 하이퍼파라미터 설정 (B작업자 지침 기준)
xgb = XGBClassifier(random_state=42, eval_metric='mlogloss')
xgb_params = {
    'max_depth': [3, 5, 7, 9, 15],
    'learning_rate': [0.1, 0.01, 0.001],
    'n_estimators': [50, 100, 200, 300]
}

# 2. GridSearchCV 수행
xgb_grid = GridSearchCV(xgb, xgb_params, cv=5, scoring='accuracy')
xgb_grid.fit(X_train, y_train)
best_xgb = xgb_grid.best_estimator_ # 최종 모델