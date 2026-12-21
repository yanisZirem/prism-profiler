"""'Annotation' tab: putative lipid / metabolite annotation of the MS1 spectra loaded from mzML/mzXML."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.analysis import profiler_lipid_annotation as lip
from app.analysis.profiler_metabolite_db import builtin_metabolites


@st.cache_data(show_spinner=False, max_entries=8)
def _library(mode, classes):
    return lip.build_library(mode, list(classes))


@st.cache_data(show_spinner=False, max_entries=4)
def _met_library(mode, entries):
    return lip.build_metabolite_library(mode, list(entries))


def _custom_entries(upload):
    """[(name, formula, category)] from a CSV/TSV with name and formula columns."""
    table = pd.read_csv(upload, sep=None, engine="python")
    cols = {str(c).strip().lower(): c for c in table.columns}
    name = next((cols[k] for k in ("name", "common_name", "compound", "metabolite") if k in cols), None)
    formula = next((cols[k] for k in ("formula", "chemical_formula", "molecular_formula") if k in cols), None)
    if name is None or formula is None:
        raise ValueError("The file needs a 'name' column and a 'formula' column.")
    table = table[[name, formula]].dropna().head(250000)
    return [(str(n), str(f), "Custom database") for n, f in table.itertuples(index=False)]


def _metabolite_database():
    """Database choice widgets; returns the entries to search."""
    upload = st.file_uploader("Custom metabolite database (optional CSV/TSV: name, formula)",
                              type=["csv", "tsv", "txt"], key="met_db")
    custom = []
    if upload is not None:
        try:
            upload.seek(0)
            custom = _custom_entries(upload)
            usable = sum(1 for e in custom if lip.parse_formula(e[1]))
            st.caption(f"{usable:,} usable entries out of {len(custom):,}.")
        except Exception as exc:
            st.error(f"Cannot read this database: {exc}")
    builtin = builtin_metabolites()
    use_builtin = st.checkbox(f"Include the built-in list ({len(builtin)} common metabolites)",
                              value=True, key="met_builtin")
    return (builtin if use_builtin else []) + custom


def render_annotation_tab():
    st.markdown("#### Molecule annotation (MS1)")
    st.caption("Accurate mass + isotopic pattern, on the full-resolution spectra (before m/z "
               "binning). Putative only: isomers and lipid chain positions are not "
               "resolved. Confirm important molecules by MS/MS or a standard.")
    files = [c for c in st.session_state.get("mzml_chrom_data") or [] if c.get("ms1_mz") is not None]
    if not files:
        st.info("Load your files with **Load MS1 Spectra (mzML / mzXML)** in the sidebar, "
                "then come back here.")
        return

    kind = st.radio("Molecule type", ["Lipids", "Metabolites"], key="annot_kind", horizontal=True)
    pre = "lip" if kind == "Lipids" else "met"
    noun = "lipid" if kind == "Lipids" else "metabolite"

    labels = [f"{c['file']}  ({c['class']})" for c in files]
    chosen = st.multiselect("Spectra to annotate (averaged)", labels, default=labels, key=f"{pre}_files")
    sel = [c for c, lab in zip(files, labels) if lab in chosen]
    if not sel:
        return
    detected = next((c.get("polarity") for c in sel if c.get("polarity")), "negative")
    c1, c2, c3, c4 = st.columns(4)
    modes = ["positive", "negative"]
    mode = c1.radio("Ion mode", modes, index=modes.index(detected), key=f"{pre}_mode", horizontal=True)
    tol = c2.number_input("Mass tolerance (ppm)", 1.0, 100.0, 10.0 if pre == "lip" else 5.0, 1.0, key=f"{pre}_tol",
                          help="Orbitrap: 3-10 ppm. Q-TOF: 10-30 ppm.")
    min_rel = c3.number_input("Min. intensity (% base peak)", 0.01, 20.0, 0.5, 0.1, key=f"{pre}_minrel")
    shift = c4.number_input("Mass shift correction (ppm)", -100.0, 100.0, 0.0, 0.5, key=f"{pre}_shift",
                            help="Subtracted from observed m/z. Use the median error shown after a first run.")
    if pre == "lip":
        classes = st.multiselect("Lipid classes", list(lip.CLASSES), default=list(lip.CLASSES), key="lip_classes")
        entries, ready = tuple(classes), bool(classes)
    else:
        entries = tuple(_metabolite_database())
        ready = bool(entries)

    signature = (tuple(chosen), mode, tol, min_rel, shift, hash(entries),
                 tuple(float(c["ms1_int"].sum()) for c in sel))
    if st.button("Annotate spectra", type="primary", key=f"{pre}_run", disabled=not ready):
        from profiler_progress import Progress
        with Progress(f"Annotating {noun}s") as _bar:
            _bar.progress(0.02, text="merging the selected spectra")
            mz = np.concatenate([c["ms1_mz"] for c in sel])
            inten = np.concatenate([c["ms1_int"] for c in sel]) / len(sel)
            mz, inten = lip.cluster_peaks(mz, inten, gap_ppm=min(tol / 2, 8.0))
            _bar.progress(0.08, text=f"building the theoretical {noun} library")
            library = (_library if pre == "lip" else _met_library)(mode, entries)
            _bar.progress(0.15, text="matching peaks")
            res = lip.annotate(mz, inten, library, tol, min_rel, shift,
                               progress=lambda f, t: _bar.progress(0.15 + 0.85 * f, text=t))
        st.session_state[f"{pre}_result"] = (signature, res, mz * (1 - shift * 1e-6), inten)

    stored = st.session_state.get(f"{pre}_result")
    if not stored:
        return
    sig, res, mz, inten = stored
    if sig != signature:
        st.warning("Settings or data changed: click **Annotate spectra** again.")
        return
    if res.empty:
        st.warning(f"No {noun} matched. Check the ion mode, raise the tolerance or lower the intensity threshold.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annotated peaks", len(res))
    m2.metric("High confidence", int((res["confidence"] == "High").sum()))
    m3.metric("Median mass error", f"{res['ppm'].median():+.1f} ppm")
    m4.metric("Lipid classes" if pre == "lip" else "Categories", res["lipid_class"].nunique())
    keep = st.multiselect("Show confidence", ["High", "Medium", "Low"], default=["High", "Medium"], key=f"{pre}_conf")
    view = res[res["confidence"].isin(keep)]
    if view.empty:
        st.info("No annotation at this confidence level.")
        return

    view = view.rename(columns={"species": "species" if pre == "lip" else "candidates"})
    cols = ["mz_obs", "species", "adduct", "formula", "mz_theo", "ppm", "rel_intensity",
            "iso_score", "m1_obs", "m1_theo", "m2_overlap", "n_adducts", "score",
            "confidence", "alternatives"]
    st.dataframe(view[[c if c != "species" or pre == "lip" else "candidates" for c in cols]], use_container_width=True, hide_index=True)

    view = view.rename(columns={"candidates": "species"})
    shown = mz <= view["mz_obs"].max() + 20
    fig = go.Figure(go.Bar(x=mz[shown], y=inten[shown], width=0.6, marker_color="#94a3b8", name="Spectrum"))
    fig.add_trace(go.Scatter(x=view["mz_obs"], y=view["intensity"], mode="markers",
                             text=view["species"] + " " + view["adduct"], name="Annotated",
                             marker=dict(color="#0891b2", size=8)))
    fig.update_layout(title="Annotated spectrum", xaxis_title="m/z", yaxis_title="Intensity",
                      height=420, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        options = [f"{r.mz_obs:.4f}  {r.species} {r.adduct}" for r in view.itertuples()]
        pick = st.selectbox("Check the isotopic pattern", options, key=f"{pre}_pick")
        row = view.iloc[options.index(pick) if pick in options else 0]
        ratio, sh = lip.isotope_pattern(dict(row["ion"]))
        obs = [lip._find(mz, inten, row["mz_theo"] + sh[k], tol * 1.5)[0] for k in (1, 2, 3)]
        obs = np.array([row["intensity"]] + obs) / row["intensity"]
        iso = go.Figure([go.Bar(name="Observed", x=["M", "M+1", "M+2", "M+3"], y=obs, marker_color="#0891b2"),
                         go.Bar(name="Theoretical", x=["M", "M+1", "M+2", "M+3"], y=ratio, marker_color="#f59e0b")])
        iso.update_layout(barmode="group", height=320, margin=dict(t=10, b=10))
        st.plotly_chart(iso, use_container_width=True)
    with b:
        counts = view.groupby(["lipid_class", "confidence"]).size().reset_index(name="n")
        bar = px.bar(counts, x="lipid_class", y="n", color="confidence", title="Annotations per class" if pre == "lip" else "Annotations per category")
        bar.update_layout(height=360, margin=dict(t=40, b=10))
        st.plotly_chart(bar, use_container_width=True)

    d1, d2 = st.columns(2)
    d1.download_button("Annotations (CSV)", res.drop(columns="ion").to_csv(index=False),
                       f"{noun}_annotations.csv", "text/csv", use_container_width=True, key=f"{pre}_dl1")
    table = lip.quantify(view, [(c["file"], c["class"], c["ms1_mz"], c["ms1_int"]) for c in sel], tol, shift)
    d2.download_button(f"{noun.capitalize()} intensities per file (CSV)",
                       table.rename(columns={"File": "ID"}).to_csv(index=False),
                       f"{noun}_intensity_matrix.csv", "text/csv", use_container_width=True, key=f"{pre}_dl2",
                       help="Columns ID, Class + one column per annotated ion. Reload it with 'Load Tabular / Omics Data' to run statistics and the lipid/metabolite enrichment.")
