import os
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, log_loss
from load_process import build_datasets

feature_cols = ["elo_difference", "neutral"] 

train1, val1, train2, test, current_elo = build_datasets("datasets\\results.csv", "datasets\\WC_2026.xlsx")

X_train1, y_train1 = train1[feature_cols], train1["targets"]
X_val, y_val = val1[feature_cols], val1["targets"]
X_train2, y_train2 = train2[feature_cols], train2["targets"]          
X_test = test[feature_cols]

# Initialization of the val-model
val_model = XGBClassifier(
    objective='multi:softprob', # We have 3 different outputs
    n_estimators=300,
    eval_metric='mlogloss',
    learning_rate=0.075,
    max_depth=6,
    random_state=42
)

# Initialization of the model
model = XGBClassifier(
    objective='multi:softprob', # We have 3 different outputs
    n_estimators=300,
    eval_metric='mlogloss',
    learning_rate=0.075,
    max_depth=6,
    random_state=42
)

# ----------------- Validation step -----------------
val_model.fit(X_train1, y_train1)

val_preds = val_model.predict(X_val)
val_probs = val_model.predict_proba(X_val)

val_log_loss = log_loss(y_val, val_probs) # Calculating the loss(mglogloss) of our model
print(f"Validation Multi-Class Log Loss: {val_log_loss:.4f}")

val_accuracy = accuracy_score(y_val, val_preds)
print(f"Validation Direct Accuracy: {val_accuracy:.2%}\n")

# ----------------- Actual model -----------------
model.fit(X_train2, y_train2)

group_stage_preds = model.predict_proba(X_test)

test_sim_df = test.copy()
test_sim_df["prob_2"] = group_stage_preds[:, 2]
test_sim_df["prob_1"] = group_stage_preds[:, 1]
test_sim_df["prob_0"] = group_stage_preds[:, 0]

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "models/xgb_model.joblib")
joblib.dump(current_elo, "models/current_elo.joblib")
test_sim_df.to_csv("outputs/group_stage_preds.csv", index=False)