import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from ucimlrepo import fetch_ucirepo

# 1. Data Import & Cleaning
iranian_churn = fetch_ucirepo(id=563)
X = iranian_churn.data.features
y = iranian_churn.data.targets

churn = pd.concat([X, y], axis=1)
churn.drop_duplicates(inplace=True)

# 2. Feature & Target Selection
predictive_columns = list(X.columns)
target_column = 'Churn'

features = churn[predictive_columns]
target = churn[target_column]

# 3. Balance the Classes (Downsampling Majority Class)
churn_predictive = pd.concat([features, target], axis=1)

no_churn_mask = churn_predictive['Churn'] == 0
no_churn = churn_predictive[no_churn_mask]
sampled_no_churn = no_churn.sample(n=450, random_state=42)

churn_mask = churn_predictive['Churn'] == 1
churn = churn_predictive[churn_mask]

churn_balanced = pd.concat([churn, sampled_no_churn], axis=0)

features = churn_balanced[predictive_columns]
target = churn_balanced[target_column]

# 4. Pipeline & Cross-Validation
rf_model = Pipeline(steps=[('clf', RandomForestClassifier(random_state=42))])

cv_results = cross_validate(
    rf_model,
    features,
    target,
    cv=5,
    scoring='f1',
    return_train_score=True,
    return_estimator=True,
)
print('Base CV F1 Score:', cv_results['test_score'].mean().round(2))

# 5. Train-Test Split & Hyperparameter Tuning (GridSearchCV)
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

grid = {
    'clf__n_estimators': [50, 100, 200],
    'clf__max_depth': [10, 15, None],
    'clf__min_samples_split': [2, 5, 10],
}

grid_search = GridSearchCV(
    rf_model,
    param_grid=grid,
    cv=5,
    return_train_score=True,
    scoring='f1',
)

grid_search.fit(X_train, y_train)
print('Best Parameters:', grid_search.best_params_)

# 6. Final Evaluation Report on Test Set
y_pred = grid_search.best_estimator_.predict(X_test)
print('\n--- Classification Report ---')
print(classification_report(y_test, y_pred))

# 7. Save trained model and default median values for frontend
default_values = {col: float(features[col].median()) for col in predictive_columns}

joblib.dump(
    {
        'best_model': grid_search.best_estimator_,
        'predictive_columns': predictive_columns,
        'default_values': default_values,
    },
    'churn_model.pkl',
)
print('\nModel saved successfully to churn_model.pkl')
