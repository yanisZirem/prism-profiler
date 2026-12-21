"""Enrichment of lipids / metabolites (section of the Enrichment tab).

Same logic as the gene / protein ORA: the lists come from the Volcano plot, the
Heatmap or the Venn/UpSet diagram (or are typed), one list per class or
comparison, and the features are the columns of the loaded dataset. Works on
any tabular dataset whose columns are lipid or metabolite names, for example
the matrix exported by the Annotation tab and re-imported with
"Load Tabular / Omics Data".
"""
import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analysis import profiler_pathway_enrichment as pe

_META = {"class", "id", "file", "rt", "sum", "target", "sample", "label"}
_DATASETS = [("Preprocessed", "preprocessed_data"), ("Data Lab table", "datalab_df"),
             ("Raw / loaded", "final_data"), ("Raw (mzML)", "data")]


@st.cache_data(show_spinner=False, max_entries=4, ttl=86400)
def _kegg(organism, refresh_token):
    return pe.kegg_pathways(organism, refresh=bool(refresh_token))


def _feature_names(df):
    return [str(c) for c in df.columns
            if str(c).lower() not in _META and not str(c).endswith("_meta")
            and pd.api.types.is_numeric_dtype(df[c])]


def _sources():
    """Lists {name: [features]} offered by the previous analyses (same sources as ORA)."""
    ss = st.session_state
    out = {}
    if ss.get("volcano_up_by_comparison") is not None or ss.get("volcano_down_by_comparison") is not None:
        out["Volcano — Upregulated per comparison"] = ss.get("volcano_up_by_comparison") or {}
        out["Volcano — Downregulated per comparison"] = ss.get("volcano_down_by_comparison") or {}
    if ss.get("heatmap_overexpressed_features"):
        out["Heatmap — Overexpressed per class"] = ss["heatmap_overexpressed_features"]
    if ss.get("heatmap_exclusive_features"):
        out["Heatmap — Exclusive per class"] = ss["heatmap_exclusive_features"]
    if ss.get("_venn_exclusive_features"):
        out["Venn/UpSet — Exclusive per class"] = {k: sorted(v) for k, v in ss["_venn_exclusive_features"].items()}
    return out


def _plots(res):
    lists = list(res["List"].unique())
    pick = st.selectbox("Show list", lists, key="aenr_plot_list") if len(lists) > 1 else lists[0]
    top = res[res["List"] == pick].head(15).iloc[::-1]
    if not top.empty:
        q = -np.log10(top["FDR"].clip(lower=1e-300))
        bar = go.Figure(go.Bar(x=q, y=top["Pathway"], orientation="h", marker_color="#0891b2"))
        bar.add_vline(x=-np.log10(0.05), line_dash="dash", line_color="#94a3b8")
        bar.update_layout(title=f"{pick}: -log10(FDR)", xaxis_title="-log10(FDR)",
                          height=max(320, 28 * len(top) + 120), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(bar, use_container_width=True)
    if len(lists) > 1:
        paths = res.groupby("Pathway")["p-value"].min().nsmallest(20).index
        sub = res[res["Pathway"].isin(paths)]
        dot = go.Figure(go.Scatter(
            x=sub["List"], y=sub["Pathway"], mode="markers", text=sub["Members"],
            marker=dict(size=10 + 4 * sub["Overlap"].clip(upper=10),
                        color=-np.log10(sub["p-value"].clip(lower=1e-300)), colorscale="Viridis",
                        showscale=True, colorbar=dict(title="-log10(p)"))))
        dot.update_layout(title="Pathways across lists (size = overlap)",
                          height=max(360, 26 * len(paths) + 140), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(dot, use_container_width=True)


def render_annotation_enrichment():
    st.markdown(
        '<p style="color:#64748b;font-size:13px;">Over-representation of <b>lipid classes</b> or '
        '<b>metabolite pathways</b> among your significant features. Features are the column names of '
        'the loaded dataset (e.g. <code>PC 34:1 [M+H]+</code>, <code>Glutamic acid [M-H]-</code>): use the '
        'matrix exported by the <b>Annotation</b> tab and re-import it with <i>Load Tabular / Omics Data</i>. '
        'Annotations from MS1 are putative: read the results as hypotheses.</p>', unsafe_allow_html=True)

    kind = st.radio("Molecule type", ["Lipids", "Metabolites"], key="aenr_kind", horizontal=True)
    is_lip = kind == "Lipids"

    # ── 1 · Dataset (background) ────────────────────────────────────────────
    avail = [(lab, key) for lab, key in _DATASETS
             if isinstance(st.session_state.get(key), pd.DataFrame) and not st.session_state[key].empty]
    if not avail:
        st.info("Load a dataset first (tabular matrix with lipid / metabolite names as columns).")
        return
    labels = [a[0] for a in avail]
    ds_label = st.selectbox("Dataset (its features are the background)", labels, key="aenr_ds")
    df = st.session_state[dict(avail)[ds_label]]
    ftab = pe.feature_table(_feature_names(df))
    if is_lip:
        ftab = ftab[ftab["is_lipid"]]
        st.caption(f"{len(ftab)} columns look like lipids (class + chain:double bonds).")
    else:
        ftab = ftab[~ftab["is_lipid"]]
        st.caption(f"{len(ftab)} columns are treated as metabolite names.")
    if ftab.empty:
        st.warning("No suitable feature in this dataset. Column names must look like "
                   "'PC 34:1 [M+H]+' for lipids or 'Glutamic acid [M-H]-' for metabolites.")
        return

    # ── 2 · Pathway sets ────────────────────────────────────────────────────
    if is_lip:
        kinds = st.multiselect("Sets to test", ["class", "double bonds", "carbons"],
                               default=["class", "double bonds", "carbons"], key="aenr_lip_kinds",
                               format_func={"class": "Lipid class", "double bonds": "Total double bonds",
                                            "carbons": "Total carbons"}.get)
        ann = ftab.assign(species=ftab["base"])[["species", "lipid_class", "carbons", "db"]]
        sets, background = pe.lipid_sets(ann, tuple(kinds))
        entity_of = dict(zip(ftab["feature"], ftab["base"]))
        min_default = 1
    else:
        c1, c2 = st.columns(2)
        source = c1.radio("Pathway database", ["KEGG (download)", "My file (GMT / CSV)"],
                          key="aenr_met_db", horizontal=True)
        pathways = {}
        if source.startswith("KEGG"):
            org = c2.selectbox("Organism", list(pe.KEGG_ORGANISMS), key="aenr_org")
            refresh = st.session_state.get("aenr_refresh", 0)
            if st.button("Update the KEGG download", key="aenr_refresh_btn"):
                refresh += 1
                st.session_state["aenr_refresh"] = refresh
            try:
                with st.spinner("Loading KEGG pathways (first time: about a minute)…"):
                    pathways = _kegg(pe.KEGG_ORGANISMS[org], refresh)
                st.caption(f"{len(pathways)} KEGG pathways. KEGG is free for academic use (see kegg.jp).")
            except Exception as exc:
                st.error(f"KEGG could not be loaded: {exc}. Upload your own pathway file instead.")
        else:
            up = c2.file_uploader("Pathways (GMT, or CSV with 'pathway' and 'metabolite' columns)",
                                  type=["gmt", "csv", "tsv", "txt"], key="aenr_met_file")
            if up is not None:
                try:
                    raw = up.getvalue().decode("utf-8", errors="replace")
                    pathways = pe.parse_gmt(raw) if up.name.lower().endswith(".gmt") else \
                        pe.parse_pathway_table(pd.read_csv(io.StringIO(raw), sep=None, engine="python"))
                    st.caption(f"{len(pathways)} pathways loaded.")
                except Exception as exc:
                    st.error(f"Cannot read this file: {exc}")
        if not pathways:
            return
        names = {f: pe.candidate_names(b) for f, b in zip(ftab["feature"], ftab["base"])}
        feat_sets, mapped = pe.map_metabolites(names, pathways)
        st.caption(f"{len(mapped)} of {len(names)} features match a database metabolite by name.")
        if not mapped:
            st.warning("No feature name matches the database. Check the names in your column headers.")
            return
        only = st.checkbox("Background = features found in the database", value=True, key="aenr_only_mapped",
                           help="Recommended: metabolites absent from the database cannot be enriched.")
        entity_of = {f: f for f in names}
        sets, background = feat_sets, (set(mapped) if only else set(names))
        min_default = 2

    # ── 3 · Lists (same sources as the gene / protein ORA) ──────────────────
    sources = _sources()
    options = list(sources) + ["Manual"]
    if not sources:
        st.info("Run a **Volcano Plot** or **Heatmap** (Biomarkers tab) or a **Venn/UpSet** (Comparisons tab) "
                "to fill the lists automatically, or type them below.")
    src = st.radio("Source:", options, key="aenr_src", horizontal=True)
    lists = {}
    if src == "Manual":
        n = st.number_input("Number of lists", 1, 10, 1, key="aenr_nlists")
        for i in range(int(n)):
            c1, c2 = st.columns([1, 3])
            nm = c1.text_input("Name", f"List_{i + 1}", key=f"aenr_mname_{i}")
            txt = c2.text_area("Features (one per line, or separated by commas)", key=f"aenr_mtxt_{i}", height=90)
            lists[nm] = [t.strip() for t in re.split(r"[,\n;]+", txt) if t.strip()]
    else:
        lists = {k: list(v) for k, v in sources[src].items() if v}
        if lists:
            st.success(f"{sum(len(v) for v in lists.values())} features across {len(lists)} list(s).")
            with st.expander("Preview the lists"):
                for k, v in lists.items():
                    st.caption(f"**{k}** ({len(v)}): {', '.join(map(str, v[:25]))}{'…' if len(v) > 25 else ''}")
        else:
            st.warning("This source has no features yet.")

    by_base = {}
    for f, b in zip(ftab["feature"], ftab["base"]):
        by_base.setdefault(b, []).append(f)
    selected, report = {}, []
    for name, feats in lists.items():
        ents = set()
        for f in map(str, feats):
            if f in entity_of:
                ents.add(entity_of[f])
            elif f in by_base:
                ents.add(entity_of[by_base[f][0]])
        selected[name] = ents & background
        report.append(f"{name}: {len(selected[name])}/{len(feats)} usable")
    if report:
        st.caption(" · ".join(report))

    c1, c2 = st.columns(2)
    mo = c1.number_input("Min. overlap", 1, 10, min_default, key="aenr_minov")
    npaths = c2.slider("Max pathways to display (per list)", 1, 100, 20, key="aenr_npaths")
    ready = any(selected.values())
    if st.button("▶ Run enrichment", type="primary", key="aenr_run", disabled=not ready, use_container_width=True):
        parts = []
        for name, ents in selected.items():
            if ents:
                r = pe.ora(ents, background, sets, min_overlap=int(mo), min_size=1 if is_lip else 2)
                if not r.empty:
                    parts.append(r.head(int(npaths)).assign(List=name))
        st.session_state["aenr_res"] = (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), kind)
    stored = st.session_state.get("aenr_res")
    if not stored or stored[1] != kind:
        return
    res = stored[0]
    if res.empty:
        st.warning("No pathway reaches the minimum overlap. Lower it or use larger lists.")
        return
    res = res[["List"] + [c for c in res.columns if c != "List"]]
    st.dataframe(res, use_container_width=True, hide_index=True)
    _plots(res)
    st.download_button("Enrichment (CSV)", res.to_csv(index=False), f"{kind.lower()}_enrichment.csv",
                       "text/csv", use_container_width=True, key="aenr_dl")
