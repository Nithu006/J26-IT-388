
from pathlib import Path
from tempfile import TemporaryDirectory

import json
import numpy as np
import sklearn
import xgboost as xgb

from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs/modeling/reference_xgboost_config.json"
)


def main():

    with CONFIG_PATH.open(
        encoding="utf-8-sig"
    ) as handle:
        config = json.load(handle)

    rng = np.random.default_rng(42)

    X = rng.normal(size=(160, 12))

    y = (
        X[:, 0]
        + X[:, 1] * X[:, 2]
        > 0
    ).astype(int)

    X_train = X[:120]
    y_train = y[:120]

    X_validation = X[120:]
    y_validation = y[120:]

    assert set(y_train.tolist()) == {0, 1}
    assert set(y_validation.tolist()) == {0, 1}

    classifier = xgb.XGBClassifier(
        **config["hyperparameters"]
    )

    classifier.fit(X_train, y_train)

    probabilities = classifier.predict_proba(
        X_validation
    )

    assert probabilities.shape == (40, 2)
    assert np.isfinite(probabilities).all()
    assert classifier.classes_.tolist() == [0, 1]

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(40),
        rtol=1e-6,
        atol=1e-7,
    )

    booster = classifier.get_booster()

    assert booster.num_features() == 12

    assert booster.num_boosted_rounds() == 200

    assert len(booster.get_dump()) == 200

    margins = classifier.predict(
        X_validation,
        output_margin=True,
    )

    expected = 1.0 / (
        1.0 + np.exp(-margins.astype(np.float64))
    )

    np.testing.assert_allclose(
        probabilities[:, 1],
        expected,
        rtol=1e-6,
        atol=1e-7,
    )

    with TemporaryDirectory() as directory:

        model_path = (
            Path(directory) / "model.ubj"
        )

        classifier.save_model(model_path)

        restored = xgb.XGBClassifier()

        restored.load_model(model_path)

        restored_probabilities = (
            restored.predict_proba(X_validation)
        )

        np.testing.assert_allclose(
            probabilities,
            restored_probabilities,
            rtol=1e-6,
            atol=1e-7,
        )

    gain = booster.get_score(
        importance_type="gain"
    )

    gain_values = np.asarray(
        list(gain.values()),
        dtype=np.float64,
    )

    assert np.isfinite(gain_values).all()

    assert np.all(gain_values >= 0)

    auc = roc_auc_score(
        y_validation,
        probabilities[:, 1],
    )

    print("=" * 65)
    print("C4 - XGBOOST COMPATIBILITY")
    print("=" * 65)

    print("XGBoost:", xgb.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("NumPy:", np.__version__)

    print("Model fitting: PASS")
    print("Probability generation: PASS")
    print("Margin transformation: PASS")
    print("Native UBJSON serialization: PASS")
    print("Reloaded prediction equivalence: PASS")
    print("Gain importance extraction: PASS")

    print("Feature count:", booster.num_features())
    print(
        "Boosting rounds:",
        booster.num_boosted_rounds(),
    )

    print("Class ordering:", classifier.classes_.tolist())

    print("Temporary fixture ROC-AUC:", auc)

    print("DS11 training: NOT PERFORMED")
    print("Overall status: PASS")


if __name__ == "__main__":
    main()
