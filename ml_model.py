from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def _to_frame(rows: Iterable[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[["snr_db", "channel", "equalize"]].copy()
    X = pd.get_dummies(X, columns=["channel"], drop_first=False)
    y = df["best_scheme"].astype("category")
    return X, y


@dataclass
class WrappedModel:
    model: RandomForestClassifier
    feature_columns: List[str]

    def transform_features(self, rows: Iterable[dict]) -> pd.DataFrame:
        X = pd.DataFrame(rows)
        X = pd.get_dummies(X, columns=["channel"], drop_first=False)
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_columns]
        return X

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)


def train_and_save_model(dataset_path: Path, model_out_path: Path) -> None:
    df = pd.read_csv(dataset_path)
    X, y = _encode_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    wrapped = WrappedModel(model=clf, feature_columns=list(X.columns))
    joblib.dump(wrapped, model_out_path)


def load_model(path: Path) -> WrappedModel:
    return joblib.load(path)


