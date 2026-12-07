"""
Model Training and Serialization Module.
Implements the three core classifiers specified in the base research paper:
1. Logistic Regression (class-weighted)
2. K-Nearest Neighbors (KNN with distance weighting and compute safeguards)
3. Random Forest (balanced-subsample ensemble)

Packages each into an end-to-end scikit-learn Pipeline with preprocessing attached,
ensuring strict data leakage prevention and identical inference behavior.
"""

import time
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.config import (
    LOGISTIC_REGRESSION_PATH,
    KNN_PATH,
    RANDOM_FOREST_PATH,
    SVC_PATH,
    LOGISTIC_REGRESSION_CONFIG,
    KNN_CONFIG,
    RANDOM_FOREST_CONFIG,
    SVC_CONFIG,
    DEFAULT_KNN_TRAIN_SAMPLES,
    DEFAULT_SVC_TRAIN_SAMPLES,
    DEFAULT_RANDOM_SEED,
)
from src.preprocessing import build_preprocessor


def create_model_pipeline(model_name: str) -> Pipeline:
    """
    Constructs an end-to-end Pipeline binding preprocessing and classifier.
    """
    preprocessor = build_preprocessor()

    if model_name == "logistic_regression":
        classifier = LogisticRegression(**LOGISTIC_REGRESSION_CONFIG)
    elif model_name == "knn":
        classifier = KNeighborsClassifier(**KNN_CONFIG)
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(**RANDOM_FOREST_CONFIG)
    elif model_name == "svc":
        classifier = SVC(**SVC_CONFIG)
    else:
        raise ValueError(f"Unknown model name: '{model_name}'. Choose from: logistic_regression, knn, random_forest, svc")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def train_single_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_train_samples: Optional[int] = None,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Trains a single model pipeline and tracks execution duration and sample sizes.
    For KNN, applies training row limits if necessary for laptop compute safety.
    """
    start_time = time.time()
    
    # Apply model-specific sample limiting (e.g. for KNN)
    X_fit = X_train
    y_fit = y_train
    n_original = len(X_train)

    if max_train_samples is not None and len(X_train) > max_train_samples:
        # Stratified subsampling to retain fraud representation
        rng = np.random.RandomState(random_seed)
        fraud_idx = y_train[y_train == 1].index
        legit_idx = y_train[y_train == 0].index
        
        # Keep all fraud in fit subset if possible, fill remaining with legit
        n_fraud_keep = min(len(fraud_idx), int(max_train_samples * 0.15))
        n_legit_keep = max_train_samples - n_fraud_keep
        
        sampled_fraud_idx = rng.choice(fraud_idx, size=n_fraud_keep, replace=False)
        sampled_legit_idx = rng.choice(legit_idx, size=n_legit_keep, replace=False)
        
        combined_idx = np.concatenate([sampled_fraud_idx, sampled_legit_idx])
        rng.shuffle(combined_idx)
        
        X_fit = X_train.loc[combined_idx]
        y_fit = y_train.loc[combined_idx]

    pipeline = create_model_pipeline(model_name)
    pipeline.fit(X_fit, y_fit)
    
    duration_sec = round(time.time() - start_time, 2)
    
    metadata = {
        "model_name": model_name,
        "training_samples_used": len(X_fit),
        "total_available_train_samples": n_original,
        "training_duration_seconds": duration_sec,
        "is_subsampled": len(X_fit) < n_original,
        "fraud_samples_in_training": int((y_fit == 1).sum()),
        "legit_samples_in_training": int((y_fit == 0).sum()),
    }

    return pipeline, metadata


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    knn_max_samples: int = DEFAULT_KNN_TRAIN_SAMPLES,
    svc_max_samples: int = DEFAULT_SVC_TRAIN_SAMPLES,
    include_svc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, Any]]]:
    """
    Trains models: Logistic Regression, KNN, Random Forest, and Support Vector Classifier (SVC).
    Returns dictionary of trained pipelines and dictionary of training metadata.
    """
    trained_pipelines = {}
    train_metadata = {}

    # 1. Logistic Regression
    lr_pipe, lr_meta = train_single_model(
        "logistic_regression",
        X_train,
        y_train,
        max_train_samples=None,
        random_seed=random_seed,
    )
    trained_pipelines["logistic_regression"] = lr_pipe
    train_metadata["logistic_regression"] = lr_meta

    # 2. K-Nearest Neighbors (with safety limit on laptop)
    knn_pipe, knn_meta = train_single_model(
        "knn",
        X_train,
        y_train,
        max_train_samples=knn_max_samples,
        random_seed=random_seed,
    )
    trained_pipelines["knn"] = knn_pipe
    train_metadata["knn"] = knn_meta

    # 3. Random Forest
    rf_pipe, rf_meta = train_single_model(
        "random_forest",
        X_train,
        y_train,
        max_train_samples=None,
        random_seed=random_seed,
    )
    trained_pipelines["random_forest"] = rf_pipe
    train_metadata["random_forest"] = rf_meta

    # 4. Support Vector Classifier (SVC)
    if include_svc:
        svc_pipe, svc_meta = train_single_model(
            "svc",
            X_train,
            y_train,
            max_train_samples=svc_max_samples,
            random_seed=random_seed,
        )
        trained_pipelines["svc"] = svc_pipe
        train_metadata["svc"] = svc_meta

    return trained_pipelines, train_metadata


def save_model_pipelines(pipelines: Dict[str, Pipeline]) -> Dict[str, str]:
    """
    Serializes trained pipelines to the models/ directory using joblib.
    """
    path_map = {
        "logistic_regression": LOGISTIC_REGRESSION_PATH,
        "knn": KNN_PATH,
        "random_forest": RANDOM_FOREST_PATH,
        "svc": SVC_PATH,
    }

    saved_paths = {}
    for name, pipe in pipelines.items():
        dest = path_map.get(name)
        if dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, dest, compress=3)
            saved_paths[name] = str(dest)

    return saved_paths


def load_model_pipeline(model_name: str) -> Pipeline:
    """
    Loads a serialized model pipeline from disk.
    Raises FileNotFoundError if artifact is missing.
    """
    path_map = {
        "logistic_regression": LOGISTIC_REGRESSION_PATH,
        "knn": KNN_PATH,
        "random_forest": RANDOM_FOREST_PATH,
        "svc": SVC_PATH,
    }
    target = path_map.get(model_name)
    if not target or not target.exists():
        raise FileNotFoundError(
            f"Trained model artifact for '{model_name}' not found at '{target}'. "
            "Run 'python train_model.py' to generate model artifacts."
        )

    pipeline = joblib.load(target)
    return pipeline
