"""
XGBoost-based signal classifier for trade probability scoring.

Trained on historical trade outcomes with walk-forward validation.
Features: technical indicators + time + market structure.
"""
import logging
import json
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger('signal_classifier')

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False
    logger.warning("xgboost not available — classifier disabled. Install with: brew install libomp && pip install xgboost")

try:
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class SignalClassifier:
    """
    Binary classifier: predicts probability that a trade signal will be profitable.

    Usage:
        classifier = SignalClassifier()
        classifier.train(historical_features, historical_labels)
        probability = classifier.predict_probability(feature_dict)
    """

    FEATURE_COLUMNS = [
        'signal_direction', 'atr_ratio', 'rsi', 'adx',
        'macd_histogram', 'bb_percent_b', 'bb_bandwidth',
        'hour', 'day_of_week', 'is_overlap', 'atr_normalized',
        'close_vs_ema9', 'close_vs_ema21', 'consecutive_direction',
        'volume_ratio', 'h4_adx', 'h4_atr_ratio',
    ]

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.is_trained = False
        self.model_path = Path(model_path) if model_path else None
        self.feature_importance = {}

        if self.model_path and self.model_path.exists():
            self._load_model()

    def _create_model(self) -> 'XGBClassifier':
        """Create XGBoost model with optimized hyperparameters for forex."""
        if not HAS_XGBOOST:
            raise RuntimeError("xgboost not installed")

        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=1.0,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False,
        )

    def _features_to_array(self, features: Dict) -> np.ndarray:
        """Convert feature dict to array in consistent column order."""
        values = []
        for col in self.FEATURE_COLUMNS:
            val = features.get(col, 0.0)
            if isinstance(val, float) and np.isnan(val):
                val = 0.0
            values.append(float(val))
        return np.array(values).reshape(1, -1)

    def _features_list_to_df(self, features_list: List[Dict]) -> pd.DataFrame:
        """Convert list of feature dicts to DataFrame."""
        rows = []
        for feat in features_list:
            row = {}
            for col in self.FEATURE_COLUMNS:
                val = feat.get(col, 0.0)
                if isinstance(val, float) and np.isnan(val):
                    val = 0.0
                row[col] = float(val)
            rows.append(row)
        return pd.DataFrame(rows, columns=self.FEATURE_COLUMNS)

    def train(self, features_list: List[Dict], labels: List[int],
              walk_forward_splits: int = 5) -> Dict:
        """
        Train the classifier with walk-forward validation.

        Args:
            features_list: List of feature dicts (one per historical trade)
            labels: List of 1 (profitable) or 0 (loss) per trade
            walk_forward_splits: Number of time-series cross-validation folds

        Returns:
            Dict with training metrics (accuracy, feature_importance)
        """
        if not HAS_XGBOOST or not HAS_SKLEARN:
            logger.error("xgboost and scikit-learn required for training")
            return {'error': 'missing dependencies'}

        if len(features_list) < 50:
            logger.warning("Not enough data for training: %d trades (need 50+)", len(features_list))
            return {'error': 'insufficient_data'}

        X = self._features_list_to_df(features_list)
        y = np.array(labels)

        # Walk-forward validation
        tscv = TimeSeriesSplit(n_splits=min(walk_forward_splits, max(2, len(X) // 20)))
        accuracies = []

        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = self._create_model()
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict(X_val)
            acc = accuracy_score(y_val, preds)
            accuracies.append(acc)

        # Final model on all data
        self.model = self._create_model()
        self.model.fit(X, y, verbose=False)
        self.is_trained = True

        # Feature importance
        importance = self.model.feature_importances_
        self.feature_importance = dict(zip(self.FEATURE_COLUMNS, importance))
        sorted_imp = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)

        avg_acc = np.mean(accuracies)
        logger.info("Classifier trained: %.1f%% avg accuracy across %d folds",
                     avg_acc * 100, len(accuracies))
        logger.info("Top features: %s", [(k, f"{v:.3f}") for k, v in sorted_imp[:5]])

        if self.model_path:
            self._save_model()

        return {
            'accuracy': avg_acc,
            'accuracies_per_fold': accuracies,
            'feature_importance': self.feature_importance,
            'n_samples': len(X),
        }

    def predict_probability(self, features: Dict) -> float:
        """
        Predict probability that the trade will be profitable.

        Returns float between 0 and 1.
        """
        if not self.is_trained or self.model is None:
            return 0.5  # neutral if not trained

        X = self._features_to_array(features)
        proba = self.model.predict_proba(X)[0]

        # proba[1] = probability of class 1 (profitable)
        return float(proba[1]) if len(proba) > 1 else float(proba[0])

    def _save_model(self):
        """Save trained model to disk."""
        if self.model is None or self.model_path is None:
            return
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save_model(str(self.model_path))

            meta_path = self.model_path.with_suffix('.meta.json')
            meta = {
                'feature_columns': self.FEATURE_COLUMNS,
                'feature_importance': {k: float(v) for k, v in self.feature_importance.items()},
            }
            meta_path.write_text(json.dumps(meta, indent=2))
            logger.info("Model saved to %s", self.model_path)
        except Exception as e:
            logger.error("Failed to save model: %s", e)

    def _load_model(self):
        """Load trained model from disk."""
        if not HAS_XGBOOST:
            return
        try:
            self.model = self._create_model()
            self.model.load_model(str(self.model_path))
            self.is_trained = True

            meta_path = self.model_path.with_suffix('.meta.json')
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                self.feature_importance = meta.get('feature_importance', {})

            logger.info("Model loaded from %s", self.model_path)
        except Exception as e:
            logger.warning("Failed to load model: %s", e)
            self.model = None
            self.is_trained = False
