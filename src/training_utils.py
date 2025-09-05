from os import PathLike
from pathlib import Path
from typing import Callable, Dict, List
from functools import partial

import pandas as pd
import numpy.typing as npt
import numpy as np

from catboost import CatBoostClassifier, CatBoostRegressor, Pool, cv
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, log_loss, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

import optuna

from joblib import Parallel, delayed

from tqdm.auto import tqdm
from concurrent.futures import ProcessPoolExecutor

SEED = 69

def print_study_summary(study, model_type: str, to_file: bool = False, out_path: PathLike | None = None) -> None:
    if to_file:
        assert out_path is not None
        with open(out_path, 'w') as f:
            f.write(f"{model_type} study summary:\n")
            f.write(f"Number of finished trials: {len(study.trials)}\n")
            f.write("Best trial:\n")
            trial = study.best_trial
            f.write(f"  Value: {trial.value}\n")
            f.write("  Params: \n")
            for key, value in trial.params.items():
                f.write(f"   '{key}': {value},\n")
    else:
        print(f"{model_type} study summary:")
        print(f"Number of finished trials: {len(study.trials)}")
        print("Best trial:")
        trial = study.best_trial
        print(f"  Value: {trial.value}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"   '{key}': {value},")


def get_params(storage_path: PathLike):
    storage_string = f"sqlite:///{storage_path}"

    # Get all study names in the storage
    study_names = optuna.get_all_study_names(storage=storage_string)
    print("Available studies:", study_names)
    assert len(study_names) == 1
    print("Loading study:", study_names[0])
    study = optuna.load_study(
        study_name=study_names[0],
        storage=storage_string
    )
    best_params = study.best_params
    best_value = study.best_value
    return best_params, best_value


def get_class_dict(y: npt.NDArray) -> Dict[int, float]:
    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y), y=y)
    class_w = pd.DataFrame(columns=pd.Series(['class','weight']))
    class_w['class'] = np.sort(np.unique(y))
    class_w['weight'] = class_weights
    class_dict = class_w.to_dict()
    class_dict = dict(zip(class_w["class"], class_w["weight"]))
    return class_dict


def objective_catboost_classification(
    trial: optuna.Trial,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> float:
    y = df[target_col].astype(int)
    unique_labels = sorted(y.unique())
    params = {
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 0.1, log=True),
        "depth": trial.suggest_int("depth", 1, 12),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 6),
        "boosting_type": trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5),
        "iterations": trial.suggest_int("iterations", 200, 1000), 
        'random_strength': trial.suggest_int("random_strength", 10, 100),
        'border_count': trial.suggest_int("border_count", 150, 300),
        "grow_policy": trial.suggest_categorical("grow_policy", ["SymmetricTree", 'Lossguide', "Depthwise"]),
        'auto_class_weights': trial.suggest_categorical("auto_class_weights", ["None", 'Balanced', "SqrtBalanced"]),
        "used_ram_limit": "10gb",
        "eval_metric": "Logloss",
        "loss_function": "Logloss",
        "logging_level": "Silent",
    }

    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif params["bootstrap_type"] == "Bernoulli":
        params["subsample"] = trial.suggest_float("subsample", 0.1, 1, log=True)
    if params["boosting_type"] == "Ordered":
        params["grow_policy"] = 'SymmetricTree'
    if params["auto_class_weights"] == "None":
        if class_weights is not None:
            params["class_weights"] = class_weights
            params["class_weights"] = [class_weights[cls] for cls in unique_labels]
        else:
            del params["class_weight"]
    num_classes = len(unique_labels)
    if num_classes > 2:
        params["loss_function"] = "MultiClass"
        params["eval_metric"] = "MultiClass"

    x = df[predictors_cols]
    # Create CatBoost Pool from the entire dataset
    pool = Pool(
        data=x,
        label=y,
        cat_features=categorical_cols,
        thread_count=1
    )

    # Use CatBoost's built-in cross-validation
    cv_results = cv(
        pool=pool,
        params=params,
        fold_count=5,
        partition_random_seed=SEED,
        type="Stratified",
        shuffle=True,
        early_stopping_rounds=50,
        verbose_eval=False,
        return_models=False
    )

    # Get the best metric value from CV
    metric_name = f"test-{params['loss_function']}-mean"
    mean_error = cv_results[metric_name].min()

    assert isinstance(mean_error, float)
    return mean_error 


def objective_catboost_regression(
    trial: optuna.Trial,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights = None, # not used, kept for consistency with train func
) -> float:
    y = df[target_col]
    params = {
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 0.1, log=True),
        "depth": trial.suggest_int("depth", 1, 12),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 6),
        "boosting_type": trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5),
        "iterations": trial.suggest_int("iterations", 200, 1000), 
        'random_strength': trial.suggest_int("random_strength", 10, 100),
        'border_count': trial.suggest_int("border_count", 150, 300),
        "grow_policy": trial.suggest_categorical("grow_policy", ["SymmetricTree", 'Lossguide', "Depthwise"]),
        "used_ram_limit": "10gb",
        "eval_metric": "RMSE",
        "loss_function": "RMSE",
        "logging_level": "Silent",
    }

    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif params["bootstrap_type"] == "Bernoulli":
        params["subsample"] = trial.suggest_float("subsample", 0.1, 1, log=True)
    if params["boosting_type"] == "Ordered":
        params["grow_policy"] = 'SymmetricTree'

    x = df[predictors_cols]
    # Create CatBoost Pool from the entire dataset
    pool = Pool(
        data=x,
        label=y,
        cat_features=categorical_cols,
        thread_count=1
    )

    # Use CatBoost's built-in cross-validation
    cv_results = cv(
        pool=pool,
        params=params,
        fold_count=5,
        partition_random_seed=SEED,
        type="Stratified" if len(y.unique()) <= 10 else "Inverted",  # Use stratified for few unique values, else inverted
        shuffle=True,
        early_stopping_rounds=50,
        verbose_eval=False,
        return_models=False
    )

    # Get the best metric value from CV
    metric_name = f"test-{params['loss_function']}-mean"
    mean_error = cv_results[metric_name].min()

    assert isinstance(mean_error, float)
    return mean_error


# Define objective function
def objective_random_forest_classification(
    trial: optuna.Trial,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> float:
    X = df[predictors_cols]
    y = df[target_col].astype(int)
    unique_labels = sorted(y.unique())
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Suggest values for hyperparameters
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 1000, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 32),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_float("max_features", 0.1, 1.0),
        "max_samples": trial.suggest_float("max_samples", 0.6, 1.0),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "class_weight": trial.suggest_categorical("class_weight", ["None", "balanced", "balanced_subsample"]),
       # "random_state": SEED # should be disabled for paralellism
    }
    if params["class_weight"] == "None":
        if class_weights is not None:
            params["class_weight"] = class_weights
        else:
            del params["class_weight"]
    if not params["bootstrap"]:
        params["max_samples"] = None
    # Perform cross-validation
    losses = np.empty(kf.n_splits)
    for i, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
        
        rf = RandomForestClassifier(**params)
        rf.fit(X_train_fold, y_train_fold.values.ravel())
        y_pred_fold_probs = rf.predict_proba(X_val_fold)

        y_true_fold_probs = pd.get_dummies(y_val_fold)
        loss_fold = log_loss(y_true_fold_probs, y_pred_fold_probs)
        losses[i] = loss_fold

    mean_loss = np.mean(losses)
    assert isinstance(mean_loss, float)
    return mean_loss 


def objective_xgboost_classification(
    trial: optuna.Trial,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> float:
    X = df[predictors_cols]
    y = df[target_col].astype(int)
    unique_labels = sorted(y.unique())
    n_classes = len(unique_labels)
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 10, 1000),
        'max_depth': trial.suggest_int('max_depth', 1, 12),
        'grow_policy': trial.suggest_categorical('grow_policy', ['depthwise', 'lossguide']),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.99, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 100),
        'gamma': trial.suggest_float('gamma', 0.01, 0.5),
        'subsample': trial.suggest_float('subsample', 0.3, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.1, 1.0),
        'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.1, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5.0),

        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'num_class': n_classes,
        'booster': 'gbtree',
        'tree_method': 'hist',  # Faster for medium-large datasets
        'n_jobs': -1,
        'early_stopping_rounds': 50  # If using validation set
    }
    if n_classes > 2:
        params['objective'] = 'multi:softprob'
        params['eval_metric'] = 'mlogloss'

    weights = pd.Series(np.ones(y.shape[0], dtype = 'float'))
    if class_weights is not None:
        weights = y.map(class_weights)

    if y.min() == 1:
        y = y - 1

    losses = np.empty(kf.n_splits)
    for i, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
        weights_fold = weights.iloc[train_idx].values
        model = XGBClassifier(**params)
        fit_args  = [
            X_train_fold,
            y_train_fold.values.ravel()
        ]
        fit_kwargs = {
            "eval_set": [(X_val_fold, y_val_fold.values.ravel())],
            "verbose": 0,
            "sample_weight": weights_fold
        }
        model.fit(*fit_args, **fit_kwargs)
        y_pred_fold_probs = model.predict_proba(X_val_fold)
        y_true_fold_probs = pd.get_dummies(y_val_fold)
        loss = log_loss(y_true_fold_probs, y_pred_fold_probs)
        losses[i] = loss
    
    mean_error = np.mean(losses)
    assert isinstance(mean_error, float)
    return mean_error


#     objective_function: Callable,
#     df: pd.DataFrame,
#     predictors_cols: List[str],
#     categorical_cols: List[str],
#     target_col: str,
#     class_weights: Dict[int, float] | None = None,
#     study_name: str = "catboost_classification",
#     n_trials: int = 100,
#     num_cpus: int = 4,
#     share_of_cpus_to_use: float = 0.6,
#     storage_path: PathLike = Path("study.sqlite3"),
def run_optimization_joblib(
    objective_function: Callable,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None,
    study_name: str = "catboost_classification",
    n_trials: int = 100,
    num_cpus: int = 4,
    share_of_cpus_to_use: float = 0.75,
    storage_path: PathLike = Path("study.sqlite3"),
):
    # Create storage URL
    storage_string = f"sqlite:///{storage_path}"
    
    # Create study with pruner
    study = optuna.create_study(
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        direction="minimize",
        study_name=study_name,
        storage=storage_string,
        load_if_exists=True
    )
    
    # Create partial function for objective
    objective_func = partial(
        objective_function,
        df=df,
        predictors_cols=predictors_cols,
        categorical_cols=categorical_cols,
        target_col=target_col,
        class_weights=class_weights
    )
    
    # Calculate optimal number of parallel workers (60% of CPUs as in your example)
    n_workers = max(1, int(num_cpus * share_of_cpus_to_use))
    trials_per_worker = max(1, n_trials // n_workers)
    
    # Parallel optimization
    _ = Parallel(n_jobs=n_workers, backend="loky")(
        delayed(study.optimize)(
            objective_func,
            n_trials=trials_per_worker,
            show_progress_bar=False  # Disabled for parallel workers
        ) for _ in range(n_workers)
    )
    
    # Final optimization to account for any remaining trials
    remaining_trials = n_trials - (trials_per_worker * n_workers)
    if remaining_trials > 0:
        study.optimize(objective_func, n_trials=remaining_trials, show_progress_bar=True)
    
    return study



def _study_worker(args):
    """Worker function that can be pickled for multiprocessing"""
    study, objective_func, worker_id, trials_per_worker = args

    with tqdm(total=trials_per_worker, position=worker_id, desc=f"Worker {worker_id}", leave=False) as pbar:
        for _ in range(trials_per_worker):
            study.optimize(objective_func, n_trials=1)
            pbar.update(1)

def run_optimization_standard(
    objective_function: Callable,
    df: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None,
    study_name: str = "catboost_classification",
    n_trials: int = 100,
    num_cpus: int = 4,
    share_of_cpus_to_use: float = 0.6,
    storage_path: PathLike = Path("study.sqlite3"),
):
    assert 0 < share_of_cpus_to_use <= 1 
    # Create storage URL
    storage_string = f"sqlite:///{storage_path}"
    
    # Create study with pruner
    study = optuna.create_study(
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        direction="minimize",
        study_name=study_name,
        storage=storage_string,
        load_if_exists=True
    )
    
    # Create partial function for objective
    objective_func = partial(
        objective_function,
        df=df,
        predictors_cols=predictors_cols,
        categorical_cols=categorical_cols,
        target_col=target_col,
        class_weights=class_weights
    )
    
    # Calculate optimal number of parallel workers
    n_workers = max(1, int(num_cpus * share_of_cpus_to_use))
    trials_per_worker = max(1, n_trials // n_workers)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # Create partial function with study and objective_func
        args_list = [
            (study, objective_func, worker_id, trials_per_worker)
            for worker_id in range(n_workers)
        ]
        list(executor.map(_study_worker, args_list))
    remaining_trials = n_trials - (trials_per_worker * n_workers)
    if remaining_trials > 0:
        with tqdm(total=remaining_trials, desc="Final worker", position=n_workers) as pbar:
            for _ in range(remaining_trials):
                study.optimize(objective_func, n_trials=1)
                pbar.update(1)

    return study


def train_catboost_classification(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> CatBoostClassifier:

    y_train = df[target_col].astype(int)
    y_test = df_test[target_col].astype(int)
    unique_labels = sorted(y_train.unique())
    loss_function = "Logloss"
    num_classes = len(unique_labels)
    if num_classes > 2:
        loss_function = "MultiClass"

    params.update({
        "used_ram_limit": "10gb",
        "eval_metric": loss_function,
        "loss_function": loss_function,
        "thread_count": -1,  # Use all available cores
        "random_seed": SEED,  # For reproducibility
        "verbose": False  # Disable default logging
    })

    # Handle class weights - this is the critical fix
    if params.get("auto_class_weights", "None") == "None" and class_weights:
        # Convert class weights to the correct format
        params["class_weights"] = class_weights  # Keep as dictionary
    
    # Handle Ordered boosting type
    if params.get("boosting_type") == "Ordered":
        params["grow_policy"] = "SymmetricTree"

    # Create training and validation pools
    train_pool = Pool(
        data=df[predictors_cols],
        label=y_train,
        cat_features=categorical_cols
    )

    test_pool = Pool(
        data=df_test[predictors_cols],
        label=y_test,
        cat_features=categorical_cols
    )
    # Initialize and train model
    model = CatBoostClassifier(**params)
    
    model.fit(
        train_pool,
        eval_set=test_pool,
        early_stopping_rounds=50,
        verbose=100  # Print every 100 iterations
    )

    # Calculate and print metrics
    preds_train = model.predict(train_pool)
    preds_test = model.predict(test_pool)
    
    train_acc = accuracy_score(y_train, preds_train)
    test_acc = accuracy_score(y_test, preds_test)
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Best iteration: {model.get_best_iteration()}")
    print(f"Best validation score: {model.get_best_score()['validation'][loss_function]:.4f}")

    return model


def train_catboost_classification_cv(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> List[CatBoostClassifier]:

    y_train = df[target_col].astype(int)
    y_test = df_test[target_col].astype(int)
    unique_labels = sorted(y_train.unique())
    loss_function = "Logloss"
    num_classes = len(unique_labels)
    if num_classes > 2:
        loss_function = "MultiClass"

    params.update({
        "used_ram_limit": "10gb",
        "eval_metric": loss_function,
        "loss_function": loss_function,
        "thread_count": 2,
        "random_seed": SEED,  # For reproducibility
        "verbose": False  # Disable default logging
    })

    if params.get("auto_class_weights", "None") == "None" and class_weights:
        # Convert dictionary to list in the order of unique_labels
        params["class_weights"] = [class_weights.get(cls, 1.0) for cls in unique_labels]
        print(f"Class weights: {params['class_weights']}")  # Debug info

    # Handle Ordered boosting type
    if params.get("boosting_type") == "Ordered":
        params["grow_policy"] = "SymmetricTree"

    # Create training and validation pools
    train_pool = Pool(
        data=df[predictors_cols],
        label=y_train,
        cat_features=categorical_cols
    )

    test_pool = Pool(
        data=df_test[predictors_cols],
        label=y_test,
        cat_features=categorical_cols
    )

    cv_results_df, models_list = cv(
        pool=train_pool,
        params=params,
        fold_count=5,
        partition_random_seed=SEED,
        type="Stratified",
        shuffle=True,
        early_stopping_rounds=50,
        verbose_eval=False,
        return_models=True
    )

    probs_train = np.empty(
        shape=(len(models_list),len(df), num_classes)
    )
    probs_test = np.empty(
        shape=(len(models_list),len(df_test), num_classes)
    )
    for i, model in enumerate(models_list):
        probs_train[i] = model.predict(train_pool)
        probs_test[i] = model.predict(test_pool)
        # Initialize and train model
    
    preds_train = probs_train.sum(axis=0).argmax(axis=1) + 1 
    preds_test = probs_test.sum(axis=0).argmax(axis=1) + 1 

    train_acc = accuracy_score(y_train, preds_train)
    test_acc = accuracy_score(y_test, preds_test)
    
    best_iteration = (cv_results_df[f"test-{loss_function}-mean"]
       .nsmallest(1)
       .index
       .item()
    )
    best_value = cv_results_df[f"test-{loss_function}-mean"].min() 
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Best iteration: {best_iteration}")
    print(f"Best validation score: {best_value:.4f}")

    return models_list



def train_catboost_regression(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: None = None
) -> CatBoostRegressor:
    y_train = df[target_col]
    y_test = df_test[target_col]
    loss_function = "RMSE"

    params.update({
        "used_ram_limit": "10gb",
        "eval_metric": loss_function,
        "loss_function": loss_function,
        "thread_count": -1,  # Use all available cores
        "random_seed": SEED,  # For reproducibility
        "verbose": False  # Disable default logging
    })

    
    # Handle Ordered boosting type
    if params.get("boosting_type") == "Ordered":
        params["grow_policy"] = "SymmetricTree"

    # Create training and validation pools
    train_pool = Pool(
        data=df[predictors_cols],
        label=y_train,
        cat_features=categorical_cols
    )

    test_pool = Pool(
        data=df_test[predictors_cols],
        label=y_test,
        cat_features=categorical_cols
    )

    # Initialize and train model
    model = CatBoostRegressor(**params)
    
    model.fit(
        train_pool,
        eval_set=test_pool,
        early_stopping_rounds=50,
        verbose=100  # Print every 100 iterations
    )

    # Calculate and print metrics
    preds_train = model.predict(train_pool)
    preds_test = model.predict(test_pool)
    
    train_rmse = root_mean_squared_error(y_train, preds_train)
    test_rmse = root_mean_squared_error(y_test, preds_test)
    
    print(f"\nTraining RMSE: {train_rmse:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Best iteration: {model.get_best_iteration()}")
    print(f"Best validation score: {model.get_best_score()['validation'][loss_function]:.4f}")

    return model

def train_random_forest_classification(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> RandomForestClassifier:

    X_train = df[predictors_cols]
    X_test = df_test[predictors_cols]
    y_train = df[target_col].astype(int)
    y_test = df_test[target_col].astype(int)

    params.update({
        "random_state": SEED,  # For reproducibility
        "verbose": 0,  # Disable default logging
    })

    if params["class_weight"] == "None":
        if class_weights is not None:
            params["class_weight"] = class_weights
        else:
            del params["class_weight"]
    if not params["bootstrap"]:
        params["max_samples"] = None

    # Initialize and train model
    model = RandomForestClassifier(**params)
    
    model.fit(
        X_train, y_train,
    )

    # Calculate and print metrics
    preds_train = model.predict(X_train)
    preds_test = model.predict(X_test)
    
    train_acc = accuracy_score(y_train, preds_train)
    test_acc = accuracy_score(y_test, preds_test)
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    return model


def train_xgboost_classification(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> XGBClassifier:
    should_add_in_the_end = False

    X_train = df[predictors_cols]
    X_test = df_test[predictors_cols]
    y_train = df[target_col].astype(int)
    y_test = df_test[target_col].astype(int)

    weights = pd.Series(np.ones(y_train.shape[0], dtype = 'float'))
    if class_weights is not None:
        weights = y_train.map(class_weights)
    
    if y_train.min() == 1:
        should_add_in_the_end = True
        y_train = y_train - 1

    unique_labels = sorted(y_train.unique())
    n_classes = len(unique_labels)
    
    if n_classes > 2:
        params['objective'] = 'multi:softprob'
        params['eval_metric'] = 'mlogloss'

    params.update({
        # "seed": SEED,  # For reproducibility
        "verbosity": 0,  # Disable default logging
    })

    # Initialize and train model
    model = XGBClassifier(**params)
    
    model.fit(
        X_train, y_train, sample_weight=weights
    )

    # Calculate and print metrics
    preds_train = model.predict(X_train)
    preds_test = model.predict(X_test)

    if should_add_in_the_end:
        preds_train += 1
        preds_test += 1
        y_train += 1
    
    train_acc = accuracy_score(y_train, preds_train)
    test_acc = accuracy_score(y_test, preds_test)
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    return model



def train_xgboost_classification_cv(
    params,
    df: pd.DataFrame,
    df_test: pd.DataFrame,
    predictors_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    class_weights: Dict[int, float] | None = None
) -> List[XGBClassifier]:

    should_add_in_the_end = False

    X_train = df[predictors_cols]
    X_test = df_test[predictors_cols]
    y_train = df[target_col].astype(int)
    y_test = df_test[target_col].astype(int)


    weights = pd.Series(np.ones(y_train.shape[0], dtype = 'float'))
    if class_weights is not None:
        weights = y_train.map(class_weights)
    
    if y_train.min() == 1:
        should_add_in_the_end = True
        y_train = y_train - 1

    unique_labels = sorted(y_train.unique())
    num_classes = len(unique_labels)
    
    if num_classes > 2:
        params['objective'] = 'multi:softprob'
        params['eval_metric'] = 'mlogloss'

    params.update({
        # "seed": SEED,  # For reproducibility
        "verbosity": 0,  # Disable default logging
    })

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    losses = np.empty(kf.n_splits)
    models_list = list()
    for i, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
        X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
        weights_fold = weights.iloc[train_idx].values
        model = XGBClassifier(**params)
        fit_args  = [
            X_train_fold,
            y_train_fold.values.ravel()
        ]
        fit_kwargs = {
            "eval_set": [(X_val_fold, y_val_fold.values.ravel())],
            "verbose": 0,
            "sample_weight": weights_fold
        }
        model.fit(*fit_args, **fit_kwargs)
        y_pred_fold_probs = model.predict_proba(X_val_fold)
        y_true_fold_probs = pd.get_dummies(y_val_fold)
        loss = log_loss(y_true_fold_probs, y_pred_fold_probs)
        losses[i] = loss
        models_list.append(model)
    
    mean_error = np.mean(losses)
    assert isinstance(mean_error, float)

    probs_train = np.empty(
        shape=(len(models_list),len(df), num_classes)
    )
    probs_test = np.empty(
        shape=(len(models_list),len(df_test), num_classes)
    )
    for i, model in enumerate(models_list):
        probs_train[i] = model.predict_proba(X_train)
        probs_test[i] = model.predict_proba(X_test)
    
    preds_train = probs_train.sum(axis=0).argmax(axis=1) + 1 
    preds_test = probs_test.sum(axis=0).argmax(axis=1) + 1 

    if should_add_in_the_end:
        y_train += 1

    train_acc = accuracy_score(y_train, preds_train)
    test_acc = accuracy_score(y_test, preds_test)
    # Calculate and print metrics
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    return models_list

