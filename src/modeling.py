from __future__ import annotations

from typing import Dict

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

from .config import RANDOM_STATE


def property_model_candidates() -> Dict[str, object]:
    return {
        "baseline_median": DummyRegressor(strategy="median"),

        "ridge_robust_scaled": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),

        "elastic_net_scaled": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MultiOutputRegressor(
                        ElasticNet(
                            alpha=0.05,
                            l1_ratio=0.2,
                            random_state=RANDOM_STATE,
                            max_iter=10000,
                        )
                    ),
                ),
            ]
        ),

        "svr_rbf_scaled": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "model",
                    MultiOutputRegressor(
                        SVR(
                            kernel="rbf",
                            C=3.0,
                            epsilon=0.2,
                            gamma="scale",
                        )
                    ),
                ),
            ]
        ),

        "random_forest_small_data": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        max_depth=2,
                        min_samples_leaf=4,
                        max_features=0.7,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),

        "extra_trees_small_data": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=300,
                        max_depth=2,
                        min_samples_leaf=4,
                        max_features=0.7,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def ratio_neural_network() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=(8,),
                    activation="tanh",
                    solver="lbfgs",
                    alpha=1.0,
                    max_iter=5000,
                    max_fun=30000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
