import os
import time
import json
import random
import numpy as np
import mlflow
import mlflow.xgboost
import optuna
import matplotlib.pyplot as plt

from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

from data_loader import load_and_split_data
from objective import objective
import optuna.visualization.matplotlib as optuna_viz


# -------------------------
# GLOBAL SEEDS (TASK)
# -------------------------
random.seed(42)
np.random.seed(42)


# -------------------------
# CALLBACK TO LOG TRIAL STATE
# -------------------------
def mlflow_trial_callback(study, frozen_trial):
    run_id = frozen_trial.user_attrs.get("mlflow_run_id")
    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.set_tag("trial_state", frozen_trial.state.name)


def main():
    start_time = time.time()

    # -------------------------
    # OUTPUT DIRECTORIES
    # -------------------------
    os.makedirs("/app/outputs", exist_ok=True)
    os.makedirs("/app/outputs/optuna", exist_ok=True)

    # -------------------------
    # LOAD DATA
    # -------------------------
    X_train, X_test, y_train, y_test = load_and_split_data()

    # -------------------------
    # MLFLOW SETUP
    # -------------------------
    mlflow.set_tracking_uri("file:///app/outputs/mlruns")
    mlflow.set_experiment("optuna-xgboost-optimization")

    # -------------------------
    # OPTUNA SETUP
    # -------------------------
    sampler = TPESampler(seed=42)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)

    study = optuna.create_study(
        study_name="xgboost-housing-optimization",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage="sqlite:////app/outputs/optuna/optuna_study.db",
        load_if_exists=True
    )

    # -------------------------
    # OBJECTIVE WRAPPER
    # -------------------------
    def wrapped_objective(trial):
        with mlflow.start_run(run_name=f"trial_{trial.number}"):
            run = mlflow.active_run()
            trial.set_user_attr("mlflow_run_id", run.info.run_id)

            value = objective(trial, X_train, y_train)

            for k, v in trial.params.items():
                mlflow.log_param(k, v)

            cv_mse = -value
            cv_rmse = np.sqrt(cv_mse)

            mlflow.log_metric("cv_mse", cv_mse)
            mlflow.log_metric("cv_rmse", cv_rmse)
            mlflow.log_metric("trial_number", trial.number)

            return value

    # -------------------------
    # RUN OPTIMIZATION (TASK: 100 TRIALS)
    # -------------------------
    study.optimize(
        wrapped_objective,
        n_trials=100,
        n_jobs=2,
        callbacks=[mlflow_trial_callback]
    )

    # -------------------------
    # TRAIN BEST MODEL
    # -------------------------
    best_params = study.best_params

    model = XGBRegressor(
        **best_params,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    # -------------------------
    # TEST EVALUATION
    # -------------------------
    y_pred = model.predict(X_test)

    test_mse = mean_squared_error(y_test, y_pred)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, y_pred)

    # -------------------------
    # FINAL MLFLOW RUN
    # -------------------------
    with mlflow.start_run(run_name="best_model"):
        mlflow.set_tag("best_model", "true")

        for k, v in best_params.items():
            mlflow.log_param(k, v)

        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_r2", test_r2)

        mlflow.xgboost.log_model(model, artifact_path="model")

        # Optimization history plot
        ax1 = optuna_viz.plot_optimization_history(study)
        fig1 = ax1.figure
        fig1.savefig("/app/outputs/optimization_history.png")
        plt.close(fig1)

        # Hyperparameter importance plot
        ax2 = optuna_viz.plot_param_importances(study)
        fig2 = ax2.figure
        fig2.savefig("/app/outputs/param_importance.png")
        plt.close(fig2)

    # -------------------------
    # SAVE RESULTS.JSON (TASK)
    # -------------------------
    results = {
        "n_trials_completed": len([t for t in study.trials if t.state.name == "COMPLETE"]),
        "n_trials_pruned": len([t for t in study.trials if t.state.name == "PRUNED"]),
        "best_cv_rmse": float(np.sqrt(-study.best_value)),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "best_params": best_params,
        "optimization_time_seconds": time.time() - start_time
    }

    with open("/app/outputs/results.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
