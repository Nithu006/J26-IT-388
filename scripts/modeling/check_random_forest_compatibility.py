
import inspect
import json
from pathlib import Path

import numpy as np
import sklearn
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "modeling"
    / "reference_random_forest_config.json"
)


def main():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        config = json.load(file)

    parameters = config["hyperparameters"]

    signature = inspect.signature(
        RandomForestClassifier
    )

    unsupported = (
        set(parameters)
        - set(signature.parameters)
    )

    if unsupported:
        raise RuntimeError(
            f"Unsupported parameters: "
            f"{sorted(unsupported)}"
        )

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(120, 12)
    )

    y = (
        X[:, 0] + X[:, 1] > 0
    ).astype(int)

    X_train = X[:80]
    y_train = y[:80]

    X_validation = X[80:]
    y_validation = y[80:]

    classifier = RandomForestClassifier(
        **parameters
    )

    classifier.fit(
        X_train,
        y_train,
    )

    probabilities = classifier.predict_proba(
        X_validation
    )

    assert probabilities.shape == (40, 2)

    assert np.isfinite(probabilities).all()

    assert classifier.classes_.tolist() == [0, 1]

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(40),
    )

    importance = permutation_importance(
        classifier,
        X_validation,
        y_validation,
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=1,
    )

    assert importance.importances_mean.shape == (12,)

    assert np.isfinite(
        importance.importances_mean
    ).all()

    print("=" * 65)
    print("C4 - RANDOM FOREST API COMPATIBILITY")
    print("=" * 65)

    print("Scikit-learn:", sklearn.__version__)
    print("Joblib:", joblib.__version__)
    print("Constructor compatibility: PASS")
    print("Model fitting: PASS")
    print("Probability generation: PASS")
    print("Permutation importance: PASS")
    print("Tree count:", len(classifier.estimators_))
    print("DS11 model training: NOT PERFORMED")
    print("Overall status: PASS")


if __name__ == "__main__":
    main()
