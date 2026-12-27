from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
models = {"LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
 "RandomForest": RandomForestClassifier(class_weight="balanced", random_state=42),
 "GradientBoosting": GradientBoostingClassifier(random_state=42),
 "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05)}