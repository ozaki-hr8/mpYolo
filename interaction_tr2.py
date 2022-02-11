from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score # Accuracy metrics
import pickle

df = pd.read_csv('cellphone2.csv')
X_train = df.drop('class', axis=1) # features
y_train = df['class'] # target value

df2 = pd.read_csv('angle_training.csv')
X_test = df2.drop('class', axis=1) # features
y_test = df2['class'] # target value

pipelines = {
    'lr':make_pipeline(StandardScaler(), LogisticRegression()),
    'rc':make_pipeline(StandardScaler(), RidgeClassifier()),
    'rf':make_pipeline(StandardScaler(), RandomForestClassifier()),
    'gb':make_pipeline(StandardScaler(), GradientBoostingClassifier()),
}

fit_models = {}
for algo, pipeline in pipelines.items():
    model = pipeline.fit(X_train, y_train)
    fit_models[algo] = model

for algo, model in fit_models.items():
    yhat = model.predict(X_test)
    # print(yhat)
    print(algo, accuracy_score(y_test, yhat))

# with open('cup.pkl', 'wb') as f:
#     pickle.dump(fit_models['rf'], f)
