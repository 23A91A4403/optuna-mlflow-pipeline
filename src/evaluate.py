import time
import random
import json
import numpy as np
import mlflow
import mlflow.xgboost
import optuna
import matplotlib.pyplot as plt

from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.data_loader import load_and_split_data
from src.objective import objective
import optuna.visualization.matplotlib as optuna_viz


# -----------------------------
# GLOBAL SEEDS (task requirement)
# -----------------------------
random.seed(42)
np.random.seed(42)


def main():
    start_time = time.time()

    # -----------------------------
    # Load data
    # -----------------------------
    X_train, X_test, y_train, y_test = load_and_split_data()

    # -----------------------------
    # MLflow configuration
    # -----------------------------
    mlflow.set_tracking_uri("file:///app/outputs/mlruns")
    mlflow.set_experiment("optuna-xgboost-optimization")

    # -----------------------------
    # Optuna configuration
    # -----------------------------
    sampler = TPESampler(seed=42)
    pruner = MedianPruner(
        n_startup_trials=10,
        n_warmup_steps=5
    )

    study = optuna.create_study(
        study_name="xgboost-housing-optimization",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage="sqlite:///app/outputs/optuna_study.db",
        load_if_exists=True
    )

    # -----------------------------
    # Objective wrapper (MLflow logging)
    # -----------------------------
    def wrapped_objective(trial):
        with mlflow.start_run(run_name=f"trial_{trial.number}"):

            value = objective(trial, X_train, y_train)

            # Log hyperparameters
            for param_name, param_value in trial.params.items():
                mlflow.log_param(param_name, param_value)

            # Metrics
            cv_mse = -value
            cv_rmse = np.sqrt(cv_mse)

            mlflow.log_metric("cv_mse", cv_mse)
            mlflow.log_metric("cv_rmse", cv_rmse)
            mlflow.log_metric("trial_number", trial.number)

            # Trial state tag
            mlflow.set_tag("trial_state", trial.state.name)

            return value

    # -----------------------------
    # Run optimization
    # -----------------------------
    study.optimize(
        wrapped_objective,
        n_trials=100,
        n_jobs=2
    )

    # -----------------------------
    # Train best model on full training set
    # -----------------------------
    best_params = study.best_params

    best_model = XGBRegressor(
        **best_params,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1
    )

    best_model.fit(X_train, y_train)

    # -----------------------------
    # Test set evaluation
    # -----------------------------
    y_pred = best_model.predict(X_test)

    test_mse = mean_squared_error(y_test, y_pred)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, y_pred)

    # -----------------------------
    # Final MLflow run for best model
    # -----------------------------
    with mlflow.start_run(run_name="best_model_run"):
        mlflow.set_tag("best_model", "true")

        for k, v in best_params.items():
            mlflow.log_param(k, v)

        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_r2", test_r2)

        mlflow.xgboost.log_model(
            best_model,
            artifact_path="model"
        )

        # Optimization history plot
        fig1 = optuna_viz.plot_optimization_history(study)
        fig1.savefig("/app/outputs/optimization_history.png")
        mlflow.log_artifact("/app/outputs/optimization_history.png")

        # Hyperparameter importance plot
        fig2 = optuna_viz.plot_param_importances(study)
        fig2.savefig("/app/outputs/param_importance.png")
        mlflow.log_artifact("/app/outputs/param_importance.png")

    # -----------------------------
    # Save summary JSON
    # -----------------------------
    optimization_time = time.time() - start_time

    results = {
        "n_trials_completed": len([t for t in study.trials if t.state.name == "COMPLETE"]),
        "n_trials_pruned": len([t for t in study.trials if t.state.name == "PRUNED"]),
        "best_cv_rmse": np.sqrt(-study.best_value),
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "best_params": best_params,
        "optimization_time_seconds": optimization_time
    }

    with open("/app/outputs/results.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
