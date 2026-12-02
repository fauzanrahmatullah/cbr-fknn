from typing import Dict, Tuple
from .fknn import FKNNClassifier, FEATURE_COLS, TARGET_COL, ID_COL
from .case_manager import CaseManager


class CBREngine:
    """Orkestrator Siklus 4R Case-Based Reasoning (Retrieve, Reuse, Revise, Retain)."""

    def __init__(self, case_manager: CaseManager, k: int = 3, m: float = 2.0):
        self.case_manager = case_manager
        self.k = k
        self.m = m

    def retrieve(self, query_features: Dict[str, float]) -> Dict:
        """Tahap 1 (Retrieve): Mengambil K kasus tetangga terdekat dan menghitung derajat fuzzy."""
        df = self.case_manager.read_all()
        X = df[FEATURE_COLS].values
        y = df[TARGET_COL].values
        ids = df[ID_COL].values

        x_vec = [float(query_features[col]) for col in FEATURE_COLS]
        clf = FKNNClassifier(k=self.k, m=self.m).fit(X, y, ids)
        return clf.compute_membership(x_vec)

    def reuse(self, retrieval_result: Dict, mode: str = "voting") -> Dict:
        """
        Tahap 2 (Reuse): Menentukan solusi diagnosis secara sederhana.
        - mode='voting': Menggunakan voting bobot fuzzy tertinggi (jika imbang, ambil baris paling atas).
        - mode='top_1' : Langsung mengambil diagnosis dari kasus terdekat urutan ke-1 (baris paling atas).
        """
        top_neighbor = retrieval_result["neighbors"][0]
        mem = retrieval_result["memberships"]

        if mode == "top_1":
            chosen_class = int(top_neighbor["Diagnosis"])
            reason = f"Mengadopsi langsung kasus paling mirip (baris teratas: {top_neighbor['PatientID']})."
        else:
            if mem[0] == mem[1]:
                chosen_class = int(top_neighbor["Diagnosis"])
                reason = f"Skor fuzzy imbang (50% vs 50%), memilih baris paling atas ({top_neighbor['PatientID']})."
            elif mem[0] > mem[1]:
                chosen_class = 0
                reason = f"Voting Fuzzy memenangkan Kelas 0 (Ringan: {mem[0]*100:.2f}% vs Berat: {mem[1]*100:.2f}%)."
            else:
                chosen_class = 1
                reason = f"Voting Fuzzy memenangkan Kelas 1 (Berat: {mem[1]*100:.2f}% vs Ringan: {mem[0]*100:.2f}%)."

        return {
            "suggested_diagnosis": chosen_class,
            "label_text": "Pneumonia Berat (1)" if chosen_class == 1 else "Pneumonia Ringan (0)",
            "reason": reason,
        }

    def revise_and_retain(
        self,
        patient_id: str,
        query_features: Dict[str, float],
        verified_diagnosis: int,
    ) -> Tuple[bool, str]:
        """Tahap 3 & 4 (Revise & Retain): Menyimpan kasus yang telah diverifikasi/direvisi pakar ke Case Base."""
        record = {ID_COL: patient_id, TARGET_COL: int(verified_diagnosis)}
        for col in FEATURE_COLS:
            record[col] = float(query_features[col])
        return self.case_manager.create_case(record)