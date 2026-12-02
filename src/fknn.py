from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ID_COL = "PatientID"
TARGET_COL = "Diagnosis"
FEATURE_COLS = [
    "Gender",
    "Age",
    "Cough",
    "Shortness_of_breath",
    "Chest_pain",
    "Fatigue",
    "Confusion",
    "Oxygen_saturation",
    "Crackles",
    "Sputum_color",
    "Temperature",
]


class FKNNClassifier:
    """Implementasi Fuzzy K-Nearest Neighbor (FKNN) untuk klasifikasi keparahan pneumonia."""

    def __init__(self, k: int = 3, m: float = 2.0):
        if k < 1:
            raise ValueError("Nilai K minimal 1.")
        if m <= 1.0:
            raise ValueError("Nilai fuzzifier m harus lebih besar dari 1.0.")
        self.k = k
        self.m = m
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.ids_train: np.ndarray | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray, ids: np.ndarray | None = None) -> "FKNNClassifier":
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        self.ids_train = np.asarray(ids) if ids is not None else np.arange(len(y))
        return self

    def compute_membership(self, x: np.ndarray) -> Dict:
        """Menghitung jarak Euclidean, bobot K-tetangga, dan derajat keanggotaan fuzzy u(x, l)."""
        if self.X_train is None or len(self.X_train) == 0:
            raise RuntimeError("Case base kosong. Jalankan fit() dengan data yang valid.")

        k_eff = min(self.k, len(self.X_train))
        x_vec = np.asarray(x, dtype=float)

        # Tahap 2: Euclidean Distance
        distances = np.linalg.norm(self.X_train - x_vec, axis=1)

        # Tahap 3: Urutkan jarak terkecil dan ambil K tetangga terdekat
        sorted_idx = np.argsort(distances)[:k_eff]
        top_dists = distances[sorted_idx]
        top_labels = self.y_train[sorted_idx]
        top_ids = self.ids_train[sorted_idx]

        # Tahap 4: Pembobotan jarak w_j = 1 / d_j^(2/(m-1))
        if np.any(top_dists == 0):
            weights = np.where(top_dists == 0, 1.0, 0.0)
        else:
            power = 2.0 / (self.m - 1.0)
            weights = 1.0 / (top_dists ** power)

        denominator = float(np.sum(weights))
        numerators: Dict[int, float] = {}
        memberships: Dict[int, float] = {}

        for cls in self.classes_:
            num = float(np.sum(weights[top_labels == cls]))
            numerators[int(cls)] = num
            memberships[int(cls)] = (num / denominator) if denominator > 0 else 0.0

        neighbors: List[Dict] = []
        for rank_idx in range(k_eff):
            neighbors.append({
                "Ranking": rank_idx + 1,
                "PatientID": str(top_ids[rank_idx]),
                "Jarak_Euclidean": round(float(top_dists[rank_idx]), 6),
                "Bobot_Fuzzy": round(float(weights[rank_idx]), 6),
                "Diagnosis": int(top_labels[rank_idx]),
                "Keterangan": "Berat (1)" if int(top_labels[rank_idx]) == 1 else "Ringan (0)",
            })

        return {
            "neighbors": neighbors,
            "denominator": denominator,
            "numerators": numerators,
            "memberships": memberships,
        }

    @staticmethod
    def evaluate_grid(
        X: np.ndarray,
        y: np.ndarray,
        k_values: List[int] = [3, 5, 7],
        m_values: List[float] = [1.5, 2.0, 2.5],
        reuse_mode: str = "voting",
    ) -> Tuple[List[Dict], np.ndarray]:
        """Tahap 6: Evaluasi Leave-One-Out Cross Validation untuk kombinasi K dan m."""
        loo = LeaveOneOut()
        results = []
        best_acc = -1.0
        best_cm = np.zeros((2, 2), dtype=int)

        for k in k_values:
            for m in m_values:
                y_true, y_pred = [], []
                for train_idx, test_idx in loo.split(X):
                    clf = FKNNClassifier(k=k, m=m).fit(X[train_idx], y[train_idx])
                    detail = clf.compute_membership(X[test_idx][0])
                    if reuse_mode == "top_1":
                        pred = detail["neighbors"][0]["Diagnosis"]
                    else:
                        mem = detail["memberships"]
                        pred = detail["neighbors"][0]["Diagnosis"] if mem[0] == mem[1] else (0 if mem[0] > mem[1] else 1)
                    y_true.append(int(y[test_idx][0]))
                    y_pred.append(int(pred))

                acc = accuracy_score(y_true, y_pred) * 100
                prec = precision_score(y_true, y_pred, zero_division=0) * 100
                rec = recall_score(y_true, y_pred, zero_division=0) * 100
                f1 = f1_score(y_true, y_pred, zero_division=0) * 100
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

                if acc > best_acc:
                    best_acc = acc
                    best_cm = cm

                results.append({
                    "K": k,
                    "m": m,
                    "Akurasi (%)": round(acc, 2),
                    "Precision (%)": round(prec, 2),
                    "Recall (%)": round(rec, 2),
                    "F1-Score (%)": round(f1, 2),
                })

        return results, best_cm