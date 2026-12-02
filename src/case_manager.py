import os
from typing import Dict, Optional, Tuple
import pandas as pd
from .fknn import FEATURE_COLS, TARGET_COL, ID_COL

GITHUB_CSV_URL = "https://raw.githubusercontent.com/fauzanrahmatullah/cbr-fknn/refs/heads/main/Pneuma-Normalisasi-only.csv"


class CaseManager:
    """Manajemen penyimpanan Case Base (CSV) beserta operasi CRUD untuk Revise & Retain."""

    def __init__(self, csv_path: str = "data/case_base.csv", source_url: str = GITHUB_CSV_URL):
        self.csv_path = csv_path
        self.source_url = source_url
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            self.reset_from_github()
        else:
            # Bersihkan file lama jika masih memakai koma desimal
            df = self.read_all()
            df.to_csv(self.csv_path, index=False)

    def _sanitize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mengonversi format desimal koma (,) ke titik (.) dan memastikan tipe numerik."""
        df = df.copy()
        for col in FEATURE_COLS + [TARGET_COL]:
            if col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.strip().str.replace(",", ".", regex=False)
                df[col] = pd.to_numeric(df[col])
        df[TARGET_COL] = df[TARGET_COL].astype(int)
        return df

    def reset_from_github(self) -> pd.DataFrame:
        """Mengunduh ulang dataset bersih dari GitHub sebagai basis kasus awal."""
        df = pd.read_csv(self.source_url, decimal=",")
        df = self._sanitize_df(df)
        df.to_csv(self.csv_path, index=False)
        return df

    def read_all(self) -> pd.DataFrame:
        """READ: Membaca seluruh kasus dari case_base.csv."""
        df = pd.read_csv(self.csv_path, decimal=",")
        return self._sanitize_df(df)

    def get_by_id(self, patient_id: str) -> Optional[Dict]:
        """READ (Single): Mengambil satu baris kasus berdasarkan PatientID."""
        df = self.read_all()
        matched = df[df[ID_COL].astype(str) == str(patient_id)]
        if matched.empty:
            return None
        return matched.iloc[0].to_dict()

    def generate_next_id(self) -> str:
        """Membuat ID pasien otomatis berikutnya (misal PNEU1001)."""
        df = self.read_all()
        existing = set(df[ID_COL].astype(str).tolist())
        num = len(df) + 1001
        while f"PNEU{num}" in existing:
            num += 1
        return f"PNEU{num}"

    def create_case(self, case_data: Dict) -> Tuple[bool, str]:
        """CREATE (Retain): Menambahkan kasus baru ke dalam Case Base."""
        df = self.read_all()
        pid = str(case_data.get(ID_COL, "")).strip()
        if not pid:
            pid = self.generate_next_id()

        if pid in df[ID_COL].astype(str).values:
            return False, f"PatientID '{pid}' sudah terdaftar di Case Base."

        new_row = {ID_COL: pid}
        for col in FEATURE_COLS:
            new_row[col] = float(str(case_data[col]).replace(",", "."))
        new_row[TARGET_COL] = int(case_data[TARGET_COL])

        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(self.csv_path, index=False)
        return True, f"Kasus '{pid}' berhasil disimpan (Retain) ke Case Base."

    def update_case(self, patient_id: str, updated_data: Dict) -> Tuple[bool, str]:
        """UPDATE (Revise Manual): Memperbarui fitur atau label Diagnosis kasus yang sudah ada."""
        df = self.read_all()
        mask = df[ID_COL].astype(str) == str(patient_id)
        if not mask.any():
            return False, f"PatientID '{patient_id}' tidak ditemukan."

        idx = df[mask].index[0]
        for col in FEATURE_COLS:
            if col in updated_data:
                df.at[idx, col] = float(str(updated_data[col]).replace(",", "."))
        if TARGET_COL in updated_data:
            df.at[idx, TARGET_COL] = int(updated_data[TARGET_COL])

        df.to_csv(self.csv_path, index=False)
        return True, f"Kasus '{patient_id}' berhasil direvisi (Update)."

    def delete_case(self, patient_id: str) -> Tuple[bool, str]:
        """DELETE: Menghapus kasus dari Case Base berdasarkan PatientID."""
        df = self.read_all()
        mask = df[ID_COL].astype(str) == str(patient_id)
        if not mask.any():
            return False, f"PatientID '{patient_id}' tidak ditemukan."

        df = df[~mask].reset_index(drop=True)
        df.to_csv(self.csv_path, index=False)
        return True, f"Kasus '{patient_id}' berhasil dihapus dari Case Base."