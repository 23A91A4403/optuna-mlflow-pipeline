# Optuna + MLflow XGBoost Hyperparameter Optimization Pipeline

## Project Overview
This project implements a production-grade, automated hyperparameter optimization pipeline using Optuna and MLflow. The goal is to systematically improve the performance of an XGBoost regression model on the California Housing dataset by replacing manual trial-and-error tuning with an intelligent, reproducible optimization workflow.

The pipeline demonstrates key MLOps best practices, including automated hyperparameter search, experiment tracking, early stopping through pruning, parallel optimization, and fully containerized execution using Docker.

---

## Objectives
- Perform automated hyperparameter optimization using Optuna
- Track experiments, parameters, and metrics using MLflow
- Reduce wasted computation through pruning strategies
- Ensure full reproducibility using fixed random seeds
- Package the entire workflow into a Docker container
- Generate structured outputs and visualizations for analysis

---

## Dataset
- California Housing Dataset (from scikit-learn)
- 80/20 train-test split
- Random seed: 42

---

## Model
- XGBoost Regressor
- Exactly 7 hyperparameters optimized:
  - n_estimators
  - max_depth
  - learning_rate
  - subsample
  - colsample_bytree
  - min_child_weight
  - gamma

---

## Optimization Configuration
- Optuna Sampler: TPE Sampler
- Optuna Pruner: MedianPruner  
  - n_startup_trials = 10  
  - n_warmup_steps = 5  
- Number of trials: 100
- Cross-validation: 5-fold
- Optimization metric: Negative Mean Squared Error
- Parallel execution: n_jobs = 2
- Storage backend: SQLite

---

## MLflow Tracking
- Experiment name: optuna-xgboost-optimization
- Logged for each trial:
  - All hyperparameters
  - Cross-validation MSE and RMSE
  - Trial number
  - Trial state (COMPLETE / PRUNED)
- Final best model is tagged with `best_model = true`
- Trained model is saved as an MLflow artifact

---

## How to Run (Docker)

### Build the Docker Image
```bash
docker build -t optuna-mlflow-pipeline .
docker run -v $(pwd)/outputs:/app/outputs optuna-mlflow-pipeline
```
---

## Outputs
After successful execution, the following files and directories are generated inside the `outputs/` folder:

- `results.json` – Structured summary of optimization results
- `optuna/optuna_study.db` – SQLite database containing Optuna study history
- `optimization_history.png` – Optimization progress visualization
- `param_importance.png` – Hyperparameter importance visualization
- `mlruns/` – MLflow experiment tracking data

---

## Results Summary
- Best Cross-Validation RMSE: ~45,180  
- Test RMSE: ~44,954  
- Test R² Score: ~0.85  

The tuned XGBoost model achieved strong predictive performance on the California Housing dataset, significantly improving over baseline configurations.

---

## Analysis
Detailed analysis and visualizations are provided in:

`notebooks/analysis.ipynb`
