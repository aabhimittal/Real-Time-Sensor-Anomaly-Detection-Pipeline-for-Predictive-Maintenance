"""Learned multivariate anomaly models, trained in Spark and scored in Flink.

This is the "learned" half of the pipeline: unsupervised models trained in the
nightly Spark job on historical *feature vectors* (see :mod:`pipeline.features`)
and scored live in the Flink job. They complement - do not replace - the
statistical detectors:

* the z-score / EWMA / envelope detectors catch *per-sensor* problems;
* these models catch *multivariate* problems - a sensor drifting out of its normal
  relationship with the others, even when every individual reading is in-range.

Two models are provided behind one interface (``fit`` / ``score`` / ``to_dict``):

* :class:`MahalanobisModel` (default) - learns the mean vector and covariance of
  the healthy joint distribution. A point *off the correlation ridge* (vibration
  high while temperature/pressure sit at their load-consistent levels) has a large
  Mahalanobis distance even though each individual reading is inside its normal
  range. This is exactly the conditional/contextual anomaly a per-sensor detector
  cannot see, and it is what a maintenance model most needs to catch early.
* :class:`IsolationForest` - the canonical unsupervised outlier detector. Stronger
  on *global* outliers (e.g. a fully-developed bearing fault whose feature vector
  is extreme on several axes) and weaker on the off-the-ridge case, so it is
  offered as an alternative rather than the default.

Both are implemented from scratch in pure Python: no scikit dependency, so the
whole ``pipeline/`` library still runs and unit-tests with only the standard
library, and a trained model serialises to plain JSON that can live in HDFS and be
reloaded by a different runtime.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pipeline.features import FEATURE_NAMES, FeatureVector
from pipeline.schemas import AnomalySeverity, MaintenanceAlert, SensorType


# ===========================================================================
# Mahalanobis model (default)
# ===========================================================================
def _mean_vector(X: Sequence[Sequence[float]]) -> list[float]:
    n, m = len(X), len(X[0])
    return [sum(row[j] for row in X) / n for j in range(m)]


def _covariance(
    X: Sequence[Sequence[float]], mu: Sequence[float], ridge: float
) -> list[list[float]]:
    n, m = len(X), len(mu)
    C = [[0.0] * m for _ in range(m)]
    for row in X:
        d = [row[j] - mu[j] for j in range(m)]
        for i in range(m):
            di = d[i]
            Ci = C[i]
            for j in range(m):
                Ci[j] += di * d[j]
    denom = max(1, n - 1)
    for i in range(m):
        for j in range(m):
            C[i][j] /= denom
    # Ridge regularisation keeps the matrix invertible when a feature is nearly
    # constant (e.g. a std feature) or two features are collinear.
    for i in range(m):
        C[i][i] += ridge
    return C


def _invert(A: Sequence[Sequence[float]]) -> list[list[float]]:
    """Gauss-Jordan inverse. Small matrices (6x6 here), so clarity over speed."""
    m = len(A)
    M = [list(A[i]) + [1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    for c in range(m):
        pivot_row = max(range(c, m), key=lambda r: abs(M[r][c]))
        if abs(M[pivot_row][c]) < 1e-15:
            raise ValueError("singular covariance matrix; increase ridge")
        M[c], M[pivot_row] = M[pivot_row], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r in range(m):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                M[r] = [M[r][k] - f * M[c][k] for k in range(2 * m)]
    return [row[m:] for row in M]


@dataclass
class MahalanobisModel:
    """Multivariate-Gaussian anomaly model. ``score`` returns squared Mahalanobis
    distance (>= 0); larger is more anomalous."""

    mean: list[float]
    inv_cov: list[list[float]]
    ridge: float = 1e-6
    model_type: str = "mahalanobis"

    @classmethod
    def fit(cls, X: Sequence[Sequence[float]], ridge: float = 1e-6) -> MahalanobisModel:
        X = [list(map(float, row)) for row in X]
        mu = _mean_vector(X)
        cov = _covariance(X, mu, ridge)
        return cls(mean=mu, inv_cov=_invert(cov), ridge=ridge)

    def score(self, x: Sequence[float]) -> float:
        d = [x[j] - self.mean[j] for j in range(len(self.mean))]
        Ci = self.inv_cov
        return sum(d[i] * Ci[i][j] * d[j] for i in range(len(d)) for j in range(len(d)))

    def contributions(self, x: Sequence[float]) -> list[float]:
        """Per-feature contribution to the squared Mahalanobis distance.

        The i-th term ``d_i * (Sigma^-1 d)_i`` measures how much feature i drives
        the anomaly *given the correlations* - so a sensor that has decoupled from
        the others is correctly blamed even if its marginal value looks ordinary.
        The terms sum to :meth:`score`.
        """
        m = len(self.mean)
        d = [x[j] - self.mean[j] for j in range(m)]
        Cd = [sum(self.inv_cov[i][j] * d[j] for j in range(m)) for i in range(m)]
        return [d[i] * Cd[i] for i in range(m)]

    def to_dict(self) -> dict:
        return {
            "model_type": "mahalanobis",
            "mean": self.mean,
            "inv_cov": self.inv_cov,
            "ridge": self.ridge,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MahalanobisModel:
        return cls(
            mean=[float(v) for v in d["mean"]],
            inv_cov=[[float(v) for v in row] for row in d["inv_cov"]],
            ridge=float(d.get("ridge", 1e-6)),
        )


# ===========================================================================
# Isolation Forest (alternative)
# ===========================================================================
def _harmonic(n: int) -> float:
    if n <= 0:
        return 0.0
    return math.log(n) + 0.5772156649015329  # ln(n) + Euler-Mascheroni


def _c(n: int) -> float:
    """Average unsuccessful-search path length over ``n`` points (the IForest
    normalisation constant)."""
    if n <= 1:
        return 1.0
    return 2.0 * _harmonic(n - 1) - (2.0 * (n - 1) / n)


class _Node:
    __slots__ = ("feature", "split", "left", "right", "size")

    def __init__(self, feature=-1, split=0.0, left=None, right=None, size=0):
        self.feature = feature  # -1 => external/leaf node
        self.split = split
        self.left = left
        self.right = right
        self.size = size

    def to_dict(self) -> dict:
        if self.feature == -1:
            return {"s": self.size}
        return {
            "f": self.feature,
            "v": round(self.split, 6),
            "l": self.left.to_dict(),
            "r": self.right.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> _Node:
        if "s" in d:
            return cls(feature=-1, size=int(d["s"]))
        return cls(int(d["f"]), float(d["v"]), cls.from_dict(d["l"]), cls.from_dict(d["r"]))


def _build_tree(rows, height, limit, rng):
    n = len(rows)
    if height >= limit or n <= 1:
        return _Node(feature=-1, size=n)
    features = list(range(len(rows[0])))
    rng.shuffle(features)
    for f in features:
        col = [r[f] for r in rows]
        lo, hi = min(col), max(col)
        if hi > lo:
            split = rng.uniform(lo, hi)
            left = [r for r in rows if r[f] < split]
            right = [r for r in rows if r[f] >= split]
            if left and right:
                return _Node(
                    f,
                    split,
                    _build_tree(left, height + 1, limit, rng),
                    _build_tree(right, height + 1, limit, rng),
                    n,
                )
    return _Node(feature=-1, size=n)


def _path_length(node, x, height):
    if node.feature == -1:
        return height + _c(node.size)
    branch = node.left if x[node.feature] < node.split else node.right
    return _path_length(branch, x, height + 1)


@dataclass
class IsolationForest:
    """Ensemble of isolation trees. ``score`` returns a value in (0, 1); higher is
    more anomalous (Liu, Ting & Zhou, 2008)."""

    n_trees: int = 100
    sample_size: int = 256
    seed: int = 1337
    model_type: str = "iforest"
    _trees: list = None  # type: ignore[assignment]
    _height_limit: int = 0
    _fit_sample_size: int = 0

    def fit(self, X: Sequence[Sequence[float]]) -> IsolationForest:
        X = [list(map(float, row)) for row in X]
        rng = random.Random(self.seed)
        sample_size = min(self.sample_size, len(X))
        self._fit_sample_size = sample_size
        self._height_limit = max(1, math.ceil(math.log2(max(2, sample_size))))
        self._trees = []
        for _ in range(self.n_trees):
            sample = rng.sample(X, sample_size) if len(X) > sample_size else list(X)
            self._trees.append(_build_tree(sample, 0, self._height_limit, rng))
        return self

    def score(self, x: Sequence[float]) -> float:
        avg = sum(_path_length(t, x, 0) for t in self._trees) / len(self._trees)
        return 2.0 ** (-avg / _c(self._fit_sample_size))

    def to_dict(self) -> dict:
        return {
            "model_type": "iforest",
            "n_trees": self.n_trees,
            "sample_size": self.sample_size,
            "seed": self.seed,
            "height_limit": self._height_limit,
            "fit_sample_size": self._fit_sample_size,
            "trees": [t.to_dict() for t in self._trees],
        }

    @classmethod
    def from_dict(cls, d: dict) -> IsolationForest:
        f = cls(n_trees=int(d["n_trees"]), sample_size=int(d["sample_size"]), seed=int(d["seed"]))
        f._height_limit = int(d["height_limit"])
        f._fit_sample_size = int(d["fit_sample_size"])
        f._trees = [_Node.from_dict(t) for t in d["trees"]]
        return f


def _model_from_dict(d: dict):
    if d.get("model_type") == "iforest":
        return IsolationForest.from_dict(d)
    return MahalanobisModel.from_dict(d)


# ===========================================================================
# Detector wrapper
# ===========================================================================
@dataclass
class LearnedDetector:
    """Wraps a fitted multivariate model with a calibrated threshold and per-feature
    stats, and turns an anomalous :class:`FeatureVector` into a
    :class:`MaintenanceAlert`.

    The threshold is calibrated at fit time from the training-score distribution
    (a contamination quantile) so it adapts to each fleet instead of being a magic
    constant.
    """

    model: object
    threshold: float
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    names: tuple[str, ...] = FEATURE_NAMES

    name = "learned"

    # -- fitting ----------------------------------------------------------
    @classmethod
    def fit(
        cls,
        vectors: Iterable[FeatureVector],
        model: str = "mahalanobis",
        contamination: float = 0.01,
        n_trees: int = 100,
        sample_size: int = 256,
        seed: int = 1337,
        ridge: float = 1e-6,
    ) -> LearnedDetector:
        vecs = list(vectors)
        if len(vecs) < 8:
            raise ValueError("need at least 8 feature vectors to train a useful model")
        X = [v.as_list() for v in vecs]

        if model == "iforest":
            fitted = IsolationForest(n_trees=n_trees, sample_size=sample_size, seed=seed).fit(X)
        elif model == "mahalanobis":
            fitted = MahalanobisModel.fit(X, ridge=ridge)
        else:
            raise ValueError(f"unknown model '{model}'")

        scores = sorted(fitted.score(row) for row in X)
        idx = min(len(scores) - 1, int(math.ceil((1.0 - contamination) * len(scores))) - 1)
        threshold = max(scores[idx], scores[-1] * 0.999)

        n_feat = len(X[0])
        means = tuple(sum(row[j] for row in X) / len(X) for j in range(n_feat))
        stds = []
        for j in range(n_feat):
            m = means[j]
            var = sum((row[j] - m) ** 2 for row in X) / max(1, len(X) - 1)
            stds.append(math.sqrt(var) if var > 0 else 1e-9)
        return cls(
            model=fitted,
            threshold=threshold,
            feature_means=means,
            feature_stds=tuple(stds),
            names=vecs[0].names,
        )

    # -- scoring ----------------------------------------------------------
    def score(self, fv: FeatureVector) -> float:
        return self.model.score(fv.as_list())

    def evaluate(self, fv: FeatureVector) -> MaintenanceAlert | None:
        s = self.score(fv)
        if s < self.threshold:
            return None

        # Attribution: blame the sensor(s) that drove the anomaly. If the model
        # exposes per-feature contributions (Mahalanobis), use those - they account
        # for the correlations, so the decoupled sensor is blamed rather than
        # whichever marginal happens to sit furthest from its mean. Otherwise fall
        # back to a simple marginal z-score.
        if hasattr(self.model, "contributions"):
            weights = self.model.contributions(fv.as_list())
        else:
            weights = [
                abs(fv.values[j] - self.feature_means[j]) / self.feature_stds[j]
                for j in range(len(self.names))
            ]
        contribs = sorted(zip(weights, self.names), reverse=True)
        top_sensors = _sensors_from_features(name for _, name in contribs[:2])

        return MaintenanceAlert(
            asset_id=fv.asset_id,
            severity=_severity_from_ratio(s / self.threshold if self.threshold > 0 else 1.0),
            reason=(
                f"Multivariate anomaly ({self.model.model_type} score {s:.2f} ≥ "
                f"{self.threshold:.2f}); sensors out of their normal joint pattern: "
                f"{', '.join(top_sensors)}."
            ),
            contributing_sensors=top_sensors,
            event_time_ms=fv.event_time_ms,
            recommended_action=(
                "Investigate correlated behaviour across sensors; a reading is "
                "drifting out of step with the others even though each looks in-range."
            ),
            site=fv.site,
            dedup_key=f"{fv.asset_id}:multivariate",
        )

    # -- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "learned_detector",
            "threshold": self.threshold,
            "feature_means": list(self.feature_means),
            "feature_stds": list(self.feature_stds),
            "names": list(self.names),
            "model": self.model.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> LearnedDetector:
        return cls(
            model=_model_from_dict(d["model"]),
            threshold=float(d["threshold"]),
            feature_means=tuple(float(v) for v in d["feature_means"]),
            feature_stds=tuple(float(v) for v in d["feature_stds"]),
            names=tuple(d.get("names", FEATURE_NAMES)),
        )


def _sensors_from_features(feature_names: Iterable[str]) -> list[str]:
    """Map feature names like 'vibration_mean' back to unique sensor names."""
    seen: list[str] = []
    valid = {st.value for st in SensorType}
    for name in feature_names:
        sensor = name.rsplit("_", 1)[0]
        if sensor in valid and sensor not in seen:
            seen.append(sensor)
    return seen


def _severity_from_ratio(ratio: float) -> AnomalySeverity:
    """Severity from how far the score is over the calibrated threshold - scale
    independent, so it works for both the Mahalanobis and Isolation-Forest scales."""
    if ratio >= 3.0:
        return AnomalySeverity.CRITICAL
    if ratio >= 1.5:
        return AnomalySeverity.WARNING
    return AnomalySeverity.INFO
