import pandas as pd
import streamlit as st
from src.fknn import FKNNClassifier, FEATURE_COLS, TARGET_COL, ID_COL
from src.case_manager import CaseManager
from src.cbr_engine import CBREngine

st.set_page_config(page_title="CBR-FKNN Diagnosis Pneumonia", layout="wide")

# Inisialisasi CaseManager
cm = CaseManager(csv_path="data/case_base.csv")

st.title("Sistem Diagnosis Keparahan Pneumonia (CBR + FKNN)")
st.caption("Implementasi Siklus Retrieve, Reuse, Revise, dan Retain berbasis Fuzzy K-Nearest Neighbor")

tab1, tab2, tab3 = st.tabs([
    "1. Konsultasi & Siklus CBR",
    "2. Manajemen Case Base (CRUD & Revise Manual)",
    "3. Eksperimen Parameter (K & m)"
])

# TAB 1: RETRIEVE, REUSE, REVISE & RETAIN
with tab1:
    col_param1, col_param2, col_param3 = st.columns(3)
    with col_param1:
        k_val = st.number_input("Nilai K (Jumlah Tetangga Terdekat)", min_value=1, max_value=25, value=3, step=1)
    with col_param2:
        m_val = st.number_input("Nilai Fuzzifier (m)", min_value=1.1, max_value=5.0, value=2.0, step=0.1)
    with col_param3:
        reuse_option = st.selectbox(
            "Metode Tahap Reuse",
            options=["voting", "top_1"],
            format_func=lambda x: "Voting Fuzzy (Bobot Tertinggi)" if x == "voting" else "Pilih Baris Paling Atas (Top-1 Terdekat)"
        )

    st.subheader("Input Gejala Klinis Pasien (Nilai Ter-normalisasi 0.00 - 1.00)")
    with st.form("form_konsultasi"):
        c1, c2, c3, c4 = st.columns(4)
        inputs = {}
        with c1:
            inputs["Gender"] = st.selectbox("Gender (0=P, 1=L)", [0.0, 1.0])
            inputs["Age"] = st.number_input("Age (Normalized)", 0.0, 1.0, 0.02, step=0.01)
            inputs["Cough"] = st.selectbox("Cough", [0.0, 0.33, 0.67, 1.0])
        with c2:
            inputs["Shortness_of_breath"] = st.selectbox("Shortness_of_breath", [0.0, 0.33, 0.67, 1.0])
            inputs["Chest_pain"] = st.selectbox("Chest_pain", [0.0, 0.33, 0.67, 1.0])
            inputs["Fatigue"] = st.selectbox("Fatigue", [0.0, 0.33, 0.67, 1.0])
        with c3:
            inputs["Confusion"] = st.selectbox("Confusion", [0.0, 1.0])
            inputs["Oxygen_saturation"] = st.number_input("Oxygen_saturation", 0.0, 1.0, 0.73, step=0.01)
            inputs["Crackles"] = st.selectbox("Crackles", [0.0, 1.0])
        with c4:
            inputs["Sputum_color"] = st.selectbox("Sputum_color", [0.0, 0.33, 0.67, 1.0])
            inputs["Temperature"] = st.number_input("Temperature", 0.0, 1.0, 0.50, step=0.01)

        submitted = st.form_submit_button("Proses Retrieve & Reuse", type="primary")

    if submitted:
        st.session_state["last_query"] = inputs
        engine = CBREngine(cm, k=int(k_val), m=float(m_val))
        ret_res = engine.retrieve(inputs)
        reuse_res = engine.reuse(ret_res, mode=reuse_option)
        st.session_state["last_retrieve"] = ret_res
        st.session_state["last_reuse"] = reuse_res

    if "last_retrieve" in st.session_state and "last_reuse" in st.session_state:
        ret_res = st.session_state["last_retrieve"]
        reuse_res = st.session_state["last_reuse"]
        query_data = st.session_state["last_query"]

        st.divider()
        st.subheader("Hasil Tahap Retrieve (Top-K Tetangga Terdekat)")
        st.dataframe(pd.DataFrame(ret_res["neighbors"]), use_container_width=True, hide_index=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Penyebut Total Bobot", f"{ret_res['denominator']:.4f}")
        m2.metric("Keanggotaan Kelas 0 (Ringan)", f"{ret_res['memberships'][0]*100:.2f}%")
        m3.metric("Keanggotaan Kelas 1 (Berat)", f"{ret_res['memberships'][1]*100:.2f}%")

        st.subheader("Hasil Tahap Reuse (Rekomendasi Diagnosis)")
        if reuse_res["suggested_diagnosis"] == 1:
            st.error(f"**Prediksi Sistem: {reuse_res['label_text']}** — {reuse_res['reason']}")
        else:
            st.success(f"**Prediksi Sistem: {reuse_res['label_text']}** — {reuse_res['reason']}")

        st.subheader("Tahap Revise Manual & Retain ke Case Base")
        with st.form("form_retain"):
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                new_pid = st.text_input("PatientID Baru", value=cm.generate_next_id())
            with r_col2:
                revised_diag = st.selectbox(
                    "Verifikasi / Revise Diagnosis Akhir",
                    options=[0, 1],
                    index=reuse_res["suggested_diagnosis"],
                    format_func=lambda x: "0 - Pneumonia Ringan" if x == 0 else "1 - Pneumonia Berat"
                )
            btn_retain = st.form_submit_button("Simpan ke Case Base (Retain)")
            if btn_retain:
                ok, msg = CBREngine(cm).revise_and_retain(new_pid, query_data, revised_diag)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

# TAB 2: MANAJEMEN CASE BASE (CRUD & REVISE MANUAL)
with tab2:
    df_cases = cm.read_all()

    stat1, stat2, stat3, stat4 = st.columns(4)
    stat1.metric("Total Kasus", len(df_cases))
    stat2.metric("Pneumonia Ringan (0)", int((df_cases[TARGET_COL] == 0).sum()))
    stat3.metric("Pneumonia Berat (1)", int((df_cases[TARGET_COL] == 1).sum()))
    with stat4:
        if st.button("Reset ke Dataset GitHub Awal"):
            cm.reset_from_github()
            st.rerun()

    search_q = st.text_input("Cari berdasarkan PatientID (contoh: PNEU7601):")
    view_df = df_cases[df_cases[ID_COL].str.contains(search_q, case=False, na=False)] if search_q else df_cases
    st.dataframe(view_df, use_container_width=True, height=320)

    st.divider()
    crud_create, crud_update, crud_delete = st.tabs([
        "Tambah Kasus Baru (Create)",
        "Revise / Edit Kasus (Update)",
        "Hapus Kasus (Delete)"
    ])

    # --- CREATE ---
    with crud_create:
        with st.form("crud_form_create"):
            c_pid = st.text_input("PatientID", value=cm.generate_next_id())
            cols_c = st.columns(4)
            new_vals = {}
            for idx, feat in enumerate(FEATURE_COLS):
                with cols_c[idx % 4]:
                    new_vals[feat] = st.number_input(feat, 0.0, 1.0, 0.0, step=0.01, key=f"create_{feat}")
            new_vals[TARGET_COL] = st.selectbox("Diagnosis", [0, 1], format_func=lambda x: "0 (Ringan)" if x == 0 else "1 (Berat)", key="create_diag")
            new_vals[ID_COL] = c_pid

            if st.form_submit_button("Tambah Kasus"):
                ok, msg = cm.create_case(new_vals)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    # --- UPDATE (REVISE MANUAL) ---
    with crud_update:
        selected_pid = st.selectbox("Pilih PatientID untuk Direvisi (Revise Manual)", df_cases[ID_COL].tolist())
        existing_row = cm.get_by_id(selected_pid)
        if existing_row:
            with st.form("crud_form_update"):
                cols_u = st.columns(4)
                upd_vals = {}
                for idx, feat in enumerate(FEATURE_COLS):
                    with cols_u[idx % 4]:
                        upd_vals[feat] = st.number_input(
                            feat,
                            0.0,
                            1.0,
                            float(str(existing_row[feat]).replace(",", ".")),
                            step=0.01,
                            key=f"upd_{selected_pid}_{feat}",
                        )
                upd_vals[TARGET_COL] = st.selectbox(
                    "Revisi Label Diagnosis",
                    options=[0, 1],
                    index=int(existing_row[TARGET_COL]),
                    format_func=lambda x: "0 (Ringan)" if x == 0 else "1 (Berat)",
                    key=f"upd_diag_{selected_pid}"
                )
                if st.form_submit_button("Simpan Revisi (Update)"):
                    ok, msg = cm.update_case(selected_pid, upd_vals)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

    # --- DELETE ---
    with crud_delete:
        del_pid = st.selectbox("Pilih PatientID yang Akan Dihapus", df_cases[ID_COL].tolist(), key="del_select")
        if st.button("Hapus Kasus Permanen", type="primary"):
            ok, msg = cm.delete_case(del_pid)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

# ==============================================================================
# TAB 3: EKSPERIMEN PARAMETER (TAHAP 6)
# ==============================================================================
with tab3:
    st.subheader("Evaluasi Kombinasi Parameter K dan m (Leave-One-Out CV)")
    if st.button("Jalankan Pengujian Grid Parameter"):
        df_eval = cm.read_all()
        X_eval = df_eval[FEATURE_COLS].values
        y_eval = df_eval[TARGET_COL].values
        grid_res, best_cm = FKNNClassifier.evaluate_grid(
            X_eval, y_eval, k_values=[3, 5, 7], m_values=[1.5, 2.0, 2.5], reuse_mode="voting"
        )
        df_grid = pd.DataFrame(grid_res).sort_values(by="Akurasi (%)", ascending=False)
        st.dataframe(df_grid, use_container_width=True, hide_index=True)

        st.write("**Confusion Matrix Kombinasi Terbaik:**")
        cm_df = pd.DataFrame(
            best_cm,
            index=["Aktual Ringan (0)", "Aktual Berat (1)"],
            columns=["Prediksi Ringan (0)", "Prediksi Berat (1)"]
        )
        st.table(cm_df)