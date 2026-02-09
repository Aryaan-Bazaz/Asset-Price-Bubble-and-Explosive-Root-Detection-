from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    classification_report,
    accuracy_score,
)

best_lgb_full.fit(X_train_raw, y_train)
full_lgb_train_time = time.time() - t2

proba_full = best_lgb_full.predict_proba(X_test_raw)[:, 1]
auc_full = roc_auc_score(y_test, proba_full)
pr_auc_full = average_precision_score(y_test, proba_full)

# ---- Train metrics (FULL) ----
proba_full_train = best_lgb_full.predict_proba(X_train_raw)[:, 1]
auc_full_train = roc_auc_score(y_train, proba_full_train)
pr_auc_full_train = average_precision_score(y_train, proba_full_train)

preds_full_train = (proba_full_train >= 0.5).astype(int)
preds_full_test = (proba_full >= 0.5).astype(int)

acc_full_train = accuracy_score(y_train, preds_full_train)
acc_full_test  = accuracy_score(y_test, preds_full_test)

print(f"[LightGBM (FULL)] Train ROC AUC = {auc_full_train:.4f} | Train Acc = {acc_full_train:.4f}")
print(f"[LightGBM (FULL)] Test ROC AUC  = {auc_full:.4f} | Test Acc  = {acc_full_test:.4f}")

best_lgb_cs.fit(X_train_cs, y_train_cs, sample_weight=coreset_weights)
coreset_lgb_train_time = time.time() - t5

proba_cs = best_lgb_cs.predict_proba(X_test_raw)[:, 1]
auc_cs = roc_auc_score(y_test, proba_cs)
pr_auc_cs = average_precision_score(y_test, proba_cs)

# ---- Train metrics (CORESET) ----
proba_cs_train = best_lgb_cs.predict_proba(X_train_cs)[:, 1]
auc_cs_train = roc_auc_score(y_train_cs, proba_cs_train)
pr_auc_cs_train = average_precision_score(y_train_cs, proba_cs_train)

preds_cs_train = (proba_cs_train >= 0.5).astype(int)
preds_cs_test  = (proba_cs >= 0.5).astype(int)

acc_cs_train = accuracy_score(y_train_cs, preds_cs_train)
acc_cs_test  = accuracy_score(y_test, preds_cs_test)

print(f"[LightGBM (CORESET)] Train ROC AUC = {auc_cs_train:.4f} | Train Acc = {acc_cs_train:.4f}")
print(f"[LightGBM (CORESET)] Test ROC AUC  = {auc_cs:.4f} | Test Acc  = {acc_cs_test:.4f}")


summary = {
    "model_full": "LightGBM",
    "best_params_full": gsearch_full.best_params_,
    "cv_best_score_roc_auc_full": float(gsearch_full.best_score_),
    "holdout_roc_auc_full": float(auc_full),
    "holdout_pr_auc_full": float(pr_auc_full),
    "train_roc_auc_full": float(auc_full_train),
    "train_pr_auc_full": float(pr_auc_full_train),
    "train_acc_full": float(acc_full_train),
    "test_acc_full": float(acc_full_test),
    "full_lgb_cv_time_sec": float(full_lgb_cv_time),
    "full_lgb_train_time_sec": float(full_lgb_train_time),

    "model_coreset": "LightGBM (coreset)",
    "best_params_coreset": gsearch_cs.best_params_,
    "cv_best_score_roc_auc_coreset": float(gsearch_cs.best_score_),
    "holdout_roc_auc_coreset": float(auc_cs),
    "holdout_pr_auc_coreset": float(pr_auc_cs),
    "train_roc_auc_coreset": float(auc_cs_train),
    "train_pr_auc_coreset": float(pr_auc_cs_train),
    "train_acc_coreset": float(acc_cs_train),
    "test_acc_coreset": float(acc_cs_test),
    "coreset_build_time_sec": float(coreset_build_time),
    "coreset_lgb_cv_time_sec": float(coreset_lgb_cv_time),
    "coreset_lgb_train_time_sec": float(coreset_lgb_train_time),

    "n_train_rows_full": int(len(X_train_raw)),
    "n_train_rows_coreset": int(len(X_train_cs)),
    "n_test_rows": int(len(X_test_raw)),
    "features": FEATURES,
    "coreset_frac": float(CORESET_FRAC),
}
