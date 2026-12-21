"""Pathway / class enrichment for annotated lipids and metabolites.

Framework independent (numpy / pandas / scipy; `requests` only for KEGG).

* Lipids: over-representation of lipid classes, total double bonds and total
  carbons among the selected lipid species (no external database needed).
* Metabolites: over-representation of KEGG pathways (downloaded once and cached)
  or of pathways from a user file (GMT, or CSV with pathway + metabolite).

Metabolite names are matched by a normalised name (case, stereo prefixes and
"-ic acid" / "-ate" differences ignored). Annotations from MS1 are putative:
the matching is therefore reported (what mapped, what did not).
"""
import io
import json
import os
import re
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, ttest_ind

KEGG_URL = "https://rest.kegg.jp"
KEGG_ORGANISMS = {"Human (hsa)": "hsa", "Mouse (mmu)": "mmu", "Rat (rno)": "rno",
                  "Zebrafish (dre)": "dre", "Fly (dme)": "dme", "Yeast (sce)": "sce",
                  "E. coli K-12 (eco)": "eco"}
CACHE_MAX_AGE_S = 90 * 86400


# ── Name matching ────────────────────────────────────────────────────────────
def normalize_name(name):
    """Comparable form of a metabolite name."""
    s = str(name).strip().lower()
    s = re.sub(r"^\((?:[+\-±]|[rsdl]|\d+[rs]?|[ez])\)-?", "", s)          # (S)-, (R)-, (+)-
    s = re.sub(r"^(?:dl|d|l)-(?=[a-z])", "", s)                              # D-, L-, DL-
    s = re.sub(r"(?<=[a-z0-9])ic acid\b", "ate", s)                          # citric acid -> citrate
    return re.sub(r"[^a-z0-9]+", "", s)


def candidate_names(text):
    """'Glucose / hexose (+2)' -> ['Glucose', 'hexose']; formula-only labels such as
    'hexose' stay in the list, they simply will not map."""
    text = re.sub(r"\(\+\d+\)\s*$", "", str(text)).strip()
    return [p.strip() for p in text.split(" / ") if p.strip()]


# ── Statistics ───────────────────────────────────────────────────────────────
def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        v = p[ok]
        order = np.argsort(v)
        adj = v[order] * len(v) / np.arange(1, len(v) + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        out = np.empty_like(v)
        out[order] = np.minimum(adj, 1.0)
        q[ok] = out
    return q


def ora(selected, background, pathways, min_overlap=2, min_size=2):
    """One-sided Fisher exact over-representation test.

    selected   : set of entity ids (subset of background)
    background : set of entity ids that could have been selected
    pathways   : {name: set of entity ids}
    """
    selected, background = set(selected) & set(background), set(background)
    n, k = len(background), len(selected)
    rows = []
    for name, members in pathways.items():
        m = set(members) & background
        if len(m) < min_size:
            continue
        hit = selected & m
        if len(hit) < min_overlap:
            continue
        a, b, c = len(hit), len(m) - len(hit), k - len(hit)
        d = n - len(m) - c
        _, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        expected = len(m) * k / n if n else np.nan
        rows.append({"Pathway": name, "Overlap": a, "Pathway size": len(m),
                     "Selected": k, "Background": n,
                     "Fold enrichment": a / expected if expected else np.nan,
                     "p-value": p, "Members": "; ".join(sorted(map(str, hit)))})
    res = pd.DataFrame(rows, columns=["Pathway", "Overlap", "Pathway size", "Selected", "Background",
                                      "Fold enrichment", "p-value", "Members"])
    if res.empty:
        return res
    res.insert(res.columns.get_loc("p-value") + 1, "FDR", benjamini_hochberg(res["p-value"]))
    return res.sort_values(["p-value", "Overlap"], ascending=[True, False]).reset_index(drop=True)


# ── Lipid sets (no external database) ────────────────────────────────────────
def lipid_sets(annotations, kinds=("class", "double bonds", "carbons")):
    """annotations: DataFrame with species, lipid_class, carbons, db (one row per ion).
    Returns ({set name: {species}}, background species)."""
    ann = annotations.drop_duplicates("species")
    sets = {}
    for _, r in ann.iterrows():
        sp = r["species"]
        if "class" in kinds:
            sets.setdefault(f"Class: {r['lipid_class']}", set()).add(sp)
        if "double bonds" in kinds:
            d = int(r["db"])
            label = f"{d} double bond{'s' if d != 1 else ''}" if d < 6 else "6+ double bonds"
            sets.setdefault(f"Unsaturation: {label}", set()).add(sp)
        if "carbons" in kinds:
            c = int(r["carbons"])
            band = "<=30 carbons" if c <= 30 else "31-36 carbons" if c <= 36 else \
                   "37-42 carbons" if c <= 42 else "43+ carbons"
            sets.setdefault(f"Chain length: {band}", set()).add(sp)
    return sets, set(ann["species"])


# ── Selecting features ───────────────────────────────────────────────────────
def differential(table, class_a, class_b, test="Welch t-test"):
    """File x feature table (columns File, Class + features) -> per-feature statistics
    of class_a versus class_b (log2 fold change > 0 = higher in class_a)."""
    feats = [c for c in table.columns if c not in ("File", "Class")]
    a = table.loc[table["Class"] == class_a, feats].to_numpy(float)
    b = table.loc[table["Class"] == class_b, feats].to_numpy(float)
    pos = np.concatenate([a.ravel(), b.ravel()])
    pos = pos[pos > 0]
    pseudo = (pos.min() / 2) if pos.size else 1.0
    la, lb = np.log2(a + pseudo), np.log2(b + pseudo)
    out = pd.DataFrame({"feature": feats,
                        "log2FC": la.mean(axis=0) - lb.mean(axis=0)})
    if len(a) >= 2 and len(b) >= 2:
        p = []
        for j in range(len(feats)):
            try:
                if test == "Mann-Whitney U":
                    p.append(mannwhitneyu(la[:, j], lb[:, j], alternative="two-sided").pvalue)
                else:
                    p.append(ttest_ind(la[:, j], lb[:, j], equal_var=False).pvalue)
            except Exception:
                p.append(np.nan)
        out["p-value"] = p
        out["FDR"] = benjamini_hochberg(out["p-value"])
    else:
        out["p-value"] = np.nan
        out["FDR"] = np.nan
    return out


# ── Pathway databases ────────────────────────────────────────────────────────
def parse_gmt(text):
    sets = {}
    for line in str(text).splitlines():
        parts = [p.strip() for p in line.rstrip("\n").split("\t")]
        if len(parts) >= 3 and parts[0]:
            sets[parts[0]] = {p for p in parts[2:] if p}
    return sets


def parse_pathway_table(df):
    """CSV with a pathway column and a metabolite column (one pair per row, or
    several metabolites per cell separated by ';' or '|')."""
    cols = {str(c).strip().lower(): c for c in df.columns}
    pc = next((cols[k] for k in ("pathway", "pathway_name", "term", "set") if k in cols), None)
    mc = next((cols[k] for k in ("metabolite", "compound", "name", "metabolites", "members") if k in cols), None)
    if pc is None or mc is None:
        raise ValueError("The file needs a 'pathway' column and a 'metabolite' column.")
    sets = {}
    for pw, mem in df[[pc, mc]].dropna().itertuples(index=False):
        for m in re.split(r"[;|]", str(mem)):
            if m.strip():
                sets.setdefault(str(pw).strip(), set()).add(m.strip())
    return sets


def _cache_dir():
    base = os.environ.get("PROFILER_CACHE_DIR") or os.environ.get("PROFILER_DATA_DIR") or tempfile.gettempdir()
    path = os.path.join(base, "kegg_cache")
    os.makedirs(path, exist_ok=True)
    return path


def _http_get(url):
    import requests
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.text


_OVERVIEW_MAPS = re.compile(r"^01[12]\d\d$")      # 01100 Metabolic pathways, 01110, 01120, 01200...


def _kegg_rows(text):
    """(first column, rest) of each tab separated line; tolerant to missing tabs."""
    for line in str(text).splitlines():
        if not line.strip():
            continue
        a, sep, b = line.partition("\t")
        if not sep:
            a, _, b = line.strip().partition(" ")
        yield a.strip(), b.strip()


def parse_kegg(compound_list, pathway_list, links, generic_pathway_list=""):
    """Build {pathway title: set of compound names} from KEGG REST text.

    Tolerant to the optional 'cpd:' / 'path:' prefixes. Organism pathways
    (hsa00010...) are matched to the generic maps (map00010) used by compound links.
    """
    names = {}
    for a, b in _kegg_rows(compound_list):
        m = re.search(r"C\d{5}", a)
        if m:
            names[m.group()] = [n.strip() for n in b.split(";") if n.strip()]

    def titles_from(text):
        out = {}
        for a, b in _kegg_rows(text):
            m = re.search(r"(?:map|[a-z]{2,4})(\d{5})$", a.replace("path:", ""))
            if m and not _OVERVIEW_MAPS.match(m.group(1)):
                out[m.group(1)] = re.sub(r"\s+-\s+[^-]+$", "", b)
        return out

    titles = titles_from(pathway_list) or titles_from(generic_pathway_list)
    sets = {}
    for a, b in _kegg_rows(links):
        cm = re.search(r"C\d{5}", a)
        pm = re.search(r"(\d{5})$", b)
        if cm and pm and pm.group(1) in titles:
            for n in names.get(cm.group(), []):
                sets.setdefault(titles[pm.group(1)], set()).add(n)
    return sets


def kegg_pathways(organism="hsa", fetch=_http_get, refresh=False):
    """{pathway: set of compound names (raw)}; downloaded once, cached on disk."""
    path = os.path.join(_cache_dir(), f"kegg_{organism}.json")
    if not refresh and os.path.exists(path) and time.time() - os.path.getmtime(path) < CACHE_MAX_AGE_S:
        with open(path) as fh:
            return {k: set(v) for k, v in json.load(fh).items()}
    texts = [fetch(f"{KEGG_URL}/list/compound"), fetch(f"{KEGG_URL}/list/pathway/{organism}"),
             fetch(f"{KEGG_URL}/link/pathway/compound")]
    sets = parse_kegg(*texts)
    if not sets:                       # organism list unusable: fall back on the generic maps
        sets = parse_kegg(texts[0], "", texts[2], fetch(f"{KEGG_URL}/list/pathway"))
    if not sets:
        sizes = ", ".join(f"{len(t.splitlines())} lines" for t in texts)
        raise RuntimeError(f"KEGG answered ({sizes}) but nothing could be read; "
                           f"first line: {texts[2].splitlines()[0][:80] if texts[2].strip() else 'empty'}")
    with open(path, "w") as fh:
        json.dump({k: sorted(v) for k, v in sets.items()}, fh)
    return sets


def map_metabolites(features, pathways):
    """features: {feature id: [candidate names]} (a peak may have isomers).
    Returns ({pathway: set of feature ids}, mapped feature ids)."""
    index = {}
    for pw, members in pathways.items():
        for m in members:
            index.setdefault(normalize_name(m), set()).add(pw)
    out, mapped = {}, set()
    for fid, names in features.items():
        for pw in set().union(*[index.get(normalize_name(n), set()) for n in names]) if names else set():
            out.setdefault(pw, set()).add(fid)
            mapped.add(fid)
    return out, mapped


# ── Feature names of a loaded dataset ────────────────────────────────────────
_ADDUCT_TAIL = re.compile(r"\s*\[(?:M|2M)[^\]]*\]\d*[+-]?\s*$")
_LIPID_PAIR = re.compile(r"(?<![0-9])(?:[dtm])?(\d{1,2}):(\d{1,2})(?![0-9])")
_LIPID_CLASS = re.compile(r"^([A-Za-z]+(?:[ -]?[OP]-)?)(?=[\s\d(dtm-])")


def split_adduct(name):
    """'PC 34:1 [M+H]+' -> ('PC 34:1', '[M+H]+')."""
    name = str(name).strip()
    m = _ADDUCT_TAIL.search(name)
    return (name[:m.start()].strip(), m.group().strip()) if m else (name, "")


def parse_lipid(name):
    """Species name -> dict(species, lipid_class, carbons, db) or None.
    Accepts 'PC 34:1', 'PC O-34:1', 'SM 34:1;O2', 'Cer d18:1/16:0', 'TG 16:0_18:1_18:1'."""
    base, _ = split_adduct(name)
    pairs = _LIPID_PAIR.findall(base)
    cls = _LIPID_CLASS.match(base)
    if not pairs or not cls:
        return None
    carbons = sum(int(c) for c, _ in pairs)
    db = sum(int(d) for _, d in pairs)
    if carbons < 8 or carbons > 80 or db > carbons // 2:
        return None
    return {"species": base, "lipid_class": cls.group(1).strip(), "carbons": carbons, "db": db}


def feature_table(features):
    """Parsed view of dataset feature names (one row per feature)."""
    rows = []
    for f in features:
        base, adduct = split_adduct(f)
        lip = parse_lipid(f)
        rows.append({"feature": f, "base": base, "adduct": adduct,
                     "is_lipid": lip is not None,
                     "lipid_class": lip["lipid_class"] if lip else "",
                     "carbons": lip["carbons"] if lip else 0, "db": lip["db"] if lip else 0})
    return pd.DataFrame(rows, columns=["feature", "base", "adduct", "is_lipid",
                                       "lipid_class", "carbons", "db"])
