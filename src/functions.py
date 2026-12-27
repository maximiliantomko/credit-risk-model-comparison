import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from threadpoolctl import threadpool_limits


def preprocess_data(training, validation, numerical, categorical):

    training = training.copy()
    validation = validation.copy()

    # Replace missing numerical values with training medians
    medians = training[numerical].median()

    training[numerical] = training[numerical].fillna(medians)
    validation[numerical] = validation[numerical].fillna(medians)

    # Replace missing categorical values
    training[categorical] = training[categorical].fillna("Missing")
    validation[categorical] = validation[categorical].fillna("Missing")

    # Convert categorical variables into dummy variables
    training = pd.get_dummies(training, columns=categorical, dtype=int)
    validation = pd.get_dummies(validation, columns=categorical, dtype=int)

    # Ensure training and validation have the same columns
    validation = validation.reindex(columns = training.columns, fill_value=0)

    # Standardize numerical variables
    scaler = StandardScaler()

    training[numerical] = scaler.fit_transform(training[numerical])
    validation[numerical] = scaler.transform(validation[numerical])

    return training, validation


def evaluate_model(model, family, number, epoch, X_val, y_val,
                   X_test, y_test, val_indices, save_val_predictions=False, 
                   save_test_predictions=False):
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    result = {
        "model": family,
        "config_id": f"{family}_{number:03d}_{epoch}",
        "test_auc": roc_auc_score(y_test, p_test),
        "test_brier": brier_score_loss(y_test, p_test)
    }

    for name, idx in val_indices.items():
        result[f"val_auc_{name}"] = roc_auc_score(y_val[idx], p_val[idx])
        result[f"val_brier_{name}"] = brier_score_loss(y_val[idx], p_val[idx])

    if save_val_predictions:
        result["val_predictions"] = p_val

    if save_test_predictions:
        result["test_predictions"] = p_test

    return result


def train_candidate(family, number, params, X_train, y_train,
                    X_val, y_val, X_test, y_test, val_indices, save_val_predictions=False, 
                    save_test_predictions=False):
    results = []

    with threadpool_limits(limits=1):
        if family == "MLP":
            model = MLPClassifier(
                **params, activation="relu", solver="adam",
                early_stopping=False, random_state=np.random.RandomState(42)
            )

            for epoch in range(1, 101):
                model.partial_fit(X_train, y_train, classes=[0, 1])

                if epoch in [5, 10, 25, 50, 100]:
                    results.append(evaluate_model(
                        model, family, number, epoch,
                        X_val, y_val, X_test, y_test, val_indices,
                        save_val_predictions, save_test_predictions
                    ))
        else:
            if family == "Logistic Regression":
                model = LogisticRegression(
                    **params, max_iter=1000, random_state=42
                )
            else:
                model = HistGradientBoostingClassifier(
                    **params, max_iter=200, early_stopping=True,
                    scoring="loss", random_state=42
                )

            model.fit(X_train, y_train)
            results.append(evaluate_model(
                model, family, number, 0,
                X_val, y_val, X_test, y_test, val_indices,
                save_val_predictions, save_test_predictions
            ))

    return results


def select_models(scores, draw, train_size, val_indices):
    results = []
    tags = {"Logistic Regression": "lr", "Gradient Boosting": "gb", "MLP": "mlp"}

    for scheme in val_indices:
        for metric in ["auc", "brier"]:
            val_col = f"val_{metric}_{scheme}"
            test_col = f"test_{metric}"
            ascending = metric == "brier"

            ordered = scores.sort_values(
                [val_col, "config_id"], ascending=[ascending, True]
            )
            winner = ordered.iloc[0]
            representatives = ordered.drop_duplicates("model")

            best_family = representatives.sort_values(
                [test_col, "config_id"], ascending=[ascending, True]
            ).iloc[0]
            best_config = scores.sort_values(
                [test_col, "config_id"], ascending=[ascending, True]
            ).iloc[0]

            if metric == "auc":
                family_regret = best_family[test_col] - winner[test_col]
                config_regret = best_config[test_col] - winner[test_col]
            else:
                family_regret = winner[test_col] - best_family[test_col]
                config_regret = winner[test_col] - best_config[test_col]

            row = {
                "draw": draw,
                "train_size": train_size,
                "validation_scheme": scheme,
                "metric": metric,
                "selected_model": winner["model"],
                "selected_config": winner["config_id"],
                "validation_score": winner[val_col],
                "test_auc": winner["test_auc"],
                "test_brier": winner["test_brier"],
                "test_best_family": best_family["model"],
                "family_regret": family_regret,
                "configuration_regret": config_regret
            }

            for _, rep in representatives.iterrows():
                tag = tags[rep["model"]]
                row[f"{tag}_config"] = rep["config_id"]
                row[f"{tag}_test_auc"] = rep["test_auc"]
                row[f"{tag}_test_brier"] = rep["test_brier"]

            results.append(row)

    return results

