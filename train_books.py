# train_books.py
# Trains and evaluates 6 models (Naive Bayes, Calibrated LR, Calibrated LinearSVC,
# Sklearn Ensemble with isotonic calibration, Keras Seq Embedding, and Keras TF-IDF + Seq NN).
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import load_books_dataset, make_tfidf_union
from src.keras_bench import fit_predict_keras_seq, fit_predict_keras_tfidf_seq

ART = "artifacts"
SEED = 42


def build_sklearn_models():
    """Return candidate scikit-learn classifiers with isotonic calibration."""
    lr_pipe = CalibratedClassifierCV(
        Pipeline([("vec", make_tfidf_union()),
                  ("clf", LogisticRegression(C=1.5, max_iter=2000, class_weight="balanced"))]),
        method="isotonic", cv=3,
    )
    svc_pipe = CalibratedClassifierCV(
        Pipeline([("vec", make_tfidf_union()),
                  ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=SEED))]),
        method="isotonic", cv=3,
    )
    cnb_pipe = CalibratedClassifierCV(
        Pipeline([("vec", make_tfidf_union()),
                  ("clf", ComplementNB(alpha=0.5))]),
        method="isotonic", cv=3,
    )
    return {
        "Naive Bayes (word counts)": Pipeline([
            ("vec", CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "Calibrated LR (Word+Char TF-IDF)": lr_pipe,
        "Calibrated LinearSVC (Word+Char TF-IDF)": svc_pipe,
        "Sklearn Ensemble (LR + LinearSVC + ComplementNB)": VotingClassifier(
            [("lr", lr_pipe), ("svc", svc_pipe), ("cnb", cnb_pipe)], voting="soft"
        ),
    }


def save_artifacts(metrics, report, cm, best_model, best_name, labels, X_train, X_test,
                   df_errors, test_acc, cv_acc_mean, cv_acc_std):
    """Persist evaluation metrics, model, and error examples to artifacts/."""
    os.makedirs(ART, exist_ok=True)
    metrics.to_csv(f"{ART}/metrics.csv", index=False)
    cm.to_csv(f"{ART}/confusion_matrix.csv")
    df_errors.to_csv(f"{ART}/error_examples.csv", index=False)

    with open(f"{ART}/classification_report.txt", "w") as f:
        f.write(report)
    with open(f"{ART}/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(f"{ART}/config.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "model_type": "sklearn",
            "categories": labels,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "total_size": len(X_train) + len(X_test),
            "test_accuracy": round(float(test_acc), 4),
            "cv_accuracy_mean": round(float(cv_acc_mean), 4),
            "cv_accuracy_std": round(float(cv_acc_std), 4),
        }, f, indent=2)


def main():
    df, X_all, y_all, labels = load_books_dataset()
    num_classes = len(labels)
    print(f"Kept {num_classes} genres, {len(df)} total books:")
    print(df["label"].value_counts().to_string(), "\n")

    idx_all = df.index.to_numpy()
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        X_all, y_all, idx_all, test_size=0.2, random_state=SEED, stratify=y_all
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    sklearn_models = build_sklearn_models()
    cv_f1_scores = {}
    cv_acc_stats = {}
    rows = []

    for name, model in sklearn_models.items():
        res = cross_validate(model, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
        acc, f1 = res["test_accuracy"], res["test_f1_macro"]
        cv_f1_scores[name] = float(f1.mean())
        cv_acc_stats[name] = (float(acc.mean()), float(acc.std()))
        print(f"CV {name}: accuracy {acc.mean():.4f} +/- {acc.std():.4f}, macro-F1 {f1.mean():.4f} +/- {f1.std():.4f}")

        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "CV Accuracy (mean +/- std)": f"{acc.mean():.4f} +/- {acc.std():.4f}",
            "CV Macro-F1 (mean +/- std)": f"{f1.mean():.4f} +/- {f1.std():.4f}",
            "Test Accuracy": round(accuracy_score(y_test, pred), 4),
            "Test Macro-F1": round(f1_score(y_test, pred, average="macro"), 4),
            "Test Weighted-F1": round(f1_score(y_test, pred, average="weighted"), 4),
        })

    # Unit 4 Keras benchmarks on the same CV folds
    keras_specs = [
        ("Keras Seq Embedding + GAP (Unit 4)", fit_predict_keras_seq),
        ("Keras TF-IDF + Seq NN (Unit 4)", fit_predict_keras_tfidf_seq),
    ]
    tr_sub, val_sub = train_test_split(np.arange(len(X_train)), test_size=0.15, random_state=SEED, stratify=y_train)

    for kname, fit_fn in keras_specs:
        accs, f1s = [], []
        for fold, (tr, va) in enumerate(cv.split(X_train, y_train)):
            p_va = fit_fn(X_train[tr], y_train[tr], X_train[va], y_train[va], X_train[va], num_classes, SEED + fold)
            accs.append(accuracy_score(y_train[va], p_va.argmax(1)))
            f1s.append(f1_score(y_train[va], p_va.argmax(1), average="macro"))

        print(f"CV {kname}: accuracy {np.mean(accs):.4f} +/- {np.std(accs):.4f}, "
              f"macro-F1 {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

        p_te = fit_fn(X_train[tr_sub], y_train[tr_sub], X_train[val_sub], y_train[val_sub], X_test, num_classes, SEED)
        pred_k = p_te.argmax(1)
        cv_f1_scores[kname] = float(np.mean(f1s))
        rows.append({
            "Model": kname,
            "CV Accuracy (mean +/- std)": f"{np.mean(accs):.4f} +/- {np.std(accs):.4f}",
            "CV Macro-F1 (mean +/- std)": f"{np.mean(f1s):.4f} +/- {np.std(f1s):.4f}",
            "Test Accuracy": round(accuracy_score(y_test, pred_k), 4),
            "Test Macro-F1": round(f1_score(y_test, pred_k, average="macro"), 4),
            "Test Weighted-F1": round(f1_score(y_test, pred_k, average="weighted"), 4),
        })

    majority_id = int(pd.Series(y_train).value_counts().idxmax())
    rows.append({
        "Model": f"Majority baseline ({labels[majority_id]})",
        "CV Accuracy (mean +/- std)": None,
        "CV Macro-F1 (mean +/- std)": None,
        "Test Accuracy": round(accuracy_score(y_test, [majority_id] * len(y_test)), 4),
        "Test Macro-F1": None,
        "Test Weighted-F1": None,
    })

    metrics = pd.DataFrame(rows)
    print("\n", metrics.to_string(index=False), "\n")

    best_name = max(sklearn_models.keys(), key=lambda n: cv_f1_scores[n])
    best_model = sklearn_models[best_name].fit(X_train, y_train)
    best_proba = best_model.predict_proba(X_test)
    best_pred = best_proba.argmax(1)

    sorted_p = np.sort(best_proba, axis=1)
    top1 = sorted_p[:, -1]
    gap = sorted_p[:, -1] - sorted_p[:, -2]
    print(f"Deployed Streamlit Cloud model (best CV): {best_name}")
    print(f"Test probabilities: mean top1={top1.mean():.3f}, median top1={np.median(top1):.3f}, "
          f">50%={(top1 > 0.50).mean():.1%}, mean top-2 gap={gap.mean():.3f}, median top-2 gap={np.median(gap):.3f}\n")

    y_test_str = np.array([labels[i] for i in y_test])
    best_pred_str = np.array([labels[i] for i in best_pred])
    report = classification_report(y_test_str, best_pred_str, zero_division=0)
    print(report)

    cm = pd.DataFrame(confusion_matrix(y_test_str, best_pred_str, labels=labels), index=labels, columns=labels)
    errors = pd.DataFrame({"title": df.loc[idx_test, "title"].values, "text": X_test,
                           "true": y_test_str, "pred": best_pred_str})
    errors = errors[errors["true"] != errors["pred"]].head(20)

    test_acc = accuracy_score(y_test, best_pred)
    cv_acc_mean, cv_acc_std = cv_acc_stats[best_name]
    save_artifacts(metrics, report, cm, best_model, best_name, labels, X_train, X_test,
                   errors, test_acc, cv_acc_mean, cv_acc_std)
    print(f"Saved lightweight artifacts to {ART}/")


if __name__ == "__main__":
    main()
