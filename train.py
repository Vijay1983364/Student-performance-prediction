from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
FEATURES = ['attendance', 'assignment_score', 'quiz_score', 'midterm_score', 'study_hours_per_week', 'lms_logins_per_week', 'video_completion_rate', 'discussion_posts', 'previous_grade']

def train():
    data = pd.read_csv(ROOT / 'data' / 'student_learning_analytics_dataset.csv')
    if data[FEATURES + ['at_risk']].isna().any().any():
        raise ValueError('Training dataset contains missing values')
    # Final scores are synthetic: the supplied dataset has no final-score column.
    rng = np.random.default_rng(42)
    data['synthetic_final_score'] = np.clip(0.15*data.attendance + 0.20*data.assignment_score + 0.15*data.quiz_score + 0.25*data.midterm_score + 0.20*data.previous_grade + 0.05*data.video_completion_rate + rng.normal(0, 5, len(data)), 0, 100)
    X = data[FEATURES]
    train_idx, test_idx = train_test_split(np.arange(len(data)), test_size=0.2, random_state=42, stratify=data.at_risk)
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1)
    reg.fit(X.iloc[train_idx], data.synthetic_final_score.iloc[train_idx])
    clf.fit(X.iloc[train_idx], data.at_risk.iloc[train_idx])
    actual = data.synthetic_final_score.iloc[test_idx]
    score = reg.predict(X.iloc[test_idx])
    y = data.at_risk.iloc[test_idx]
    pred = clf.predict(X.iloc[test_idx])
    prob = clf.predict_proba(X.iloc[test_idx])[:, list(clf.classes_).index(1)]
    metrics = {'dataset_rows': len(data), 'train_rows': len(train_idx), 'test_rows': len(test_idx), 'sklearn_version': sklearn.__version__, 'regression': {'mae': float(mean_absolute_error(actual, score)), 'rmse': float(np.sqrt(mean_squared_error(actual, score))), 'r2': float(r2_score(actual, score))}, 'classification': {'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)), 'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)), 'roc_auc': float(roc_auc_score(y, prob)), 'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()}, 'feature_importance': dict(zip(FEATURES, map(float, clf.feature_importances_)))}
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump({'regressor': reg, 'classifier': clf, 'features': FEATURES, 'version': '1.0', 'sklearn_version': sklearn.__version__}, ROOT / 'models' / 'models.joblib')
    (ROOT / 'models' / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    train()
