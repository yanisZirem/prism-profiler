"""Putative lipid and metabolite annotation from MS1 spectra (accurate mass + isotopic pattern).

Framework independent (numpy / pandas only). Annotations are at *sum
composition* level (e.g. PC 34:1): MS1 cannot resolve chains or isomers.
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

C13 = 1.0033548
MONO = {"C": 12.0, "H": 1.00782503, "N": 14.003074, "O": 15.99491462,
        "P": 30.973762, "S": 31.97207117, "F": 18.99840316, "I": 126.904473,
        "Br": 78.918338, "Na": 22.98976928, "K": 38.96370649, "Cl": 34.96885268}
ELECTRON = 0.00054858
# element -> [(nominal offset, exact mass shift, abundance)]
ISOTOPES = {
    "C": [(0, 0.0, 0.9893), (1, C13, 0.0107)],
    "H": [(0, 0.0, 0.999885), (1, 1.0062767, 0.000115)],
    "N": [(0, 0.0, 0.99636), (1, 0.997035, 0.00364)],
    "O": [(0, 0.0, 0.99757), (1, 1.004217, 0.00038), (2, 2.004245, 0.00205)],
    "S": [(0, 0.0, 0.9499), (1, 0.999388, 0.0075), (2, 1.995796, 0.0425)],
    "Br": [(0, 0.0, 0.5069), (2, 1.997953, 0.4931)],
    "K": [(0, 0.0, 0.932581), (2, 1.998119, 0.067302)],
    "Cl": [(0, 0.0, 0.7576), (2, 1.99705, 0.2424)],
}

# name: (elements from total chain carbons n and double bonds d,
#        chain carbon range, double bond range, pos adducts, neg adducts)
_PC_POS, _PC_NEG = ("H", "Na", "K"), ("HCOO", "CH3COO", "Cl", "CH3")
_PL_POS = ("H", "Na", "K")
CLASSES = {
    "PC":     (lambda n, d: dict(C=n + 8, H=2*n + 16 - 2*d, N=1, O=8, P=1), (24, 44), (0, 12), _PC_POS, _PC_NEG),
    "PC O-":  (lambda n, d: dict(C=n + 8, H=2*n + 18 - 2*d, N=1, O=7, P=1), (28, 44), (0, 8), _PC_POS, _PC_NEG),
    "LPC":    (lambda n, d: dict(C=n + 8, H=2*n + 18 - 2*d, N=1, O=7, P=1), (12, 24), (0, 6), _PC_POS, _PC_NEG),
    "PE":     (lambda n, d: dict(C=n + 5, H=2*n + 10 - 2*d, N=1, O=8, P=1), (28, 44), (0, 12), _PL_POS, ("H-", "Cl")),
    "PE O-":  (lambda n, d: dict(C=n + 5, H=2*n + 12 - 2*d, N=1, O=7, P=1), (30, 44), (0, 8), _PL_POS, ("H-", "Cl")),
    "LPE":    (lambda n, d: dict(C=n + 5, H=2*n + 12 - 2*d, N=1, O=7, P=1), (14, 24), (0, 6), _PL_POS, ("H-",)),
    "PS":     (lambda n, d: dict(C=n + 6, H=2*n + 10 - 2*d, N=1, O=10, P=1), (30, 44), (0, 12), _PL_POS, ("H-",)),
    "LPS":    (lambda n, d: dict(C=n + 6, H=2*n + 12 - 2*d, N=1, O=9, P=1), (16, 22), (0, 6), _PL_POS, ("H-",)),
    "PG":     (lambda n, d: dict(C=n + 6, H=2*n + 11 - 2*d, O=10, P=1), (28, 44), (0, 12), ("Na", "NH4", "K"), ("H-",)),
    "PI":     (lambda n, d: dict(C=n + 9, H=2*n + 15 - 2*d, O=13, P=1), (30, 44), (0, 12), ("Na", "NH4", "K"), ("H-",)),
    "LPI":    (lambda n, d: dict(C=n + 9, H=2*n + 17 - 2*d, O=12, P=1), (16, 22), (0, 6), ("Na",), ("H-",)),
    "PA":     (lambda n, d: dict(C=n + 3, H=2*n + 5 - 2*d, O=8, P=1), (28, 44), (0, 10), ("Na", "K"), ("H-",)),
    "SM":     (lambda n, d: dict(C=n + 5, H=2*n + 13 - 2*d, N=2, O=6, P=1), (30, 44), (0, 3), _PC_POS, _PC_NEG),
    "Cer":    (lambda n, d: dict(C=n, H=2*n + 1 - 2*d, N=1, O=3), (30, 44), (0, 3), ("H", "Na", "H-H2O"), ("H-", "Cl", "HCOO")),
    "HexCer": (lambda n, d: dict(C=n + 6, H=2*n + 11 - 2*d, N=1, O=8), (30, 44), (0, 3), ("H", "Na", "K"), ("H-", "Cl", "HCOO")),
    "DG":     (lambda n, d: dict(C=n + 3, H=2*n + 4 - 2*d, O=5), (28, 44), (0, 10), ("NH4", "Na", "K", "H-H2O"), ("Cl",)),
    "TG":     (lambda n, d: dict(C=n + 3, H=2*n + 2 - 2*d, O=6), (42, 62), (0, 14), ("NH4", "Na", "K"), ()),
    "CE":     (lambda n, d: dict(C=n + 27, H=2*n + 44 - 2*d, O=2), (14, 24), (0, 6), ("NH4", "Na", "K"), ()),
    "FA":     (lambda n, d: dict(C=n, H=2*n - 2*d, O=2), (12, 26), (0, 6), (), ("H-",)),
}

# key: (label, elements added, charge sign, prior 0..1)
ADDUCTS = {
    "H": ("[M+H]+", {"H": 1}, 1, 1.0), "Na": ("[M+Na]+", {"Na": 1}, 1, 0.9),
    "K": ("[M+K]+", {"K": 1}, 1, 0.7), "NH4": ("[M+NH4]+", {"N": 1, "H": 4}, 1, 0.9),
    "H-H2O": ("[M+H-H2O]+", {"H": -1, "O": -1}, 1, 0.4),
    "H-": ("[M-H]-", {"H": -1}, -1, 1.0), "Cl": ("[M+Cl]-", {"Cl": 1}, -1, 0.6),
    "HCOO": ("[M+HCOO]-", {"C": 1, "H": 1, "O": 2}, -1, 0.8),
    "CH3COO": ("[M+CH3COO]-", {"C": 2, "H": 3, "O": 2}, -1, 0.7),
    "CH3": ("[M-CH3]-", {"C": -1, "H": -3}, -1, 0.6),
    "H-H2O-": ("[M-H-H2O]-", {"H": -3, "O": -1}, -1, 0.3),
    "M+": ("[M]+", {}, 1, 1.0),
}
MET_ADDUCTS = {"positive": ("H", "Na", "K", "NH4", "H-H2O"),
               "negative": ("H-", "Cl", "HCOO", "H-H2O-")}


def mono_mass(formula):
    return sum(MONO[e] * k for e, k in formula.items())


def formula_str(formula):
    return "".join(f"{e}{formula[e] if formula[e] != 1 else ''}"
                   for e in ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I") if formula.get(e, 0) > 0)


@lru_cache(maxsize=20000)
def _isotopes_cached(items):
    """(relative abundance, mass shift) for nominal offsets 0..3."""
    prob = np.array([1.0, 0, 0, 0])
    shift = np.zeros(4)          # abundance weighted mass shift
    for element, count in items:
        for _ in range(count if element in ISOTOPES else 0):
            p, s = np.zeros(4), np.zeros(4)
            for off, dm, ab in ISOTOPES[element]:
                p[off:] += prob[:4 - off] * ab
                s[off:] += (shift[:4 - off] + prob[:4 - off] * dm) * ab
            prob, shift = p, s
    mean = np.divide(shift, prob, out=np.zeros(4), where=prob > 0)
    return prob / prob[0], mean


def isotope_pattern(formula):
    return _isotopes_cached(tuple(sorted((e, int(k)) for e, k in formula.items() if k > 0)))


def build_library(mode, classes=None, adducts=None):
    """All theoretical ions for 'positive' or 'negative' mode, sorted by m/z."""
    rows = []
    for name in (classes or CLASSES):
        build, (cmin, cmax), (dmin, dmax), pos, neg = CLASSES[name]
        for key in (pos if mode == "positive" else neg):
            if adducts and ADDUCTS[key][0] not in adducts:
                continue
            label, delta, sign, prior = ADDUCTS[key]
            for n in range(cmin, cmax + 1):
                for d in range(dmin, min(dmax, n // 2 - 1 if n > 3 else 0) + 1):
                    neutral = build(n, d)
                    ion = dict(neutral)
                    for e, k in delta.items():
                        ion[e] = ion.get(e, 0) + k
                    suffix = ";O2" if name in ("SM", "Cer", "HexCer") else ""
                    species = f"{name}{'' if name.endswith('-') else ' '}{n}:{d}{suffix}"
                    rows.append((mono_mass(ion) - sign * ELECTRON, species, name, n, d,
                                 label, prior, formula_str(neutral), tuple(sorted(ion.items()))))
    lib = pd.DataFrame(rows, columns=["mz", "species", "lipid_class", "carbons", "db",
                                      "adduct", "prior", "formula", "ion"])
    return lib.sort_values("mz", kind="stable").reset_index(drop=True)


def parse_formula(text):
    """'C6H12O6' -> ({'C': 6, ...}, is_cation). None if it cannot be used."""
    text = str(text).strip()
    cation = text.endswith("+")
    body = text[:-1] if cation else text
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", body):
        return None
    formula = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", body):
        if element not in MONO:
            return None
        formula[element] = formula.get(element, 0) + int(count or 1)
    return (formula, cation) if formula.get("C") else None


def build_metabolite_library(mode, entries):
    """entries: [(name, formula, category)]. Isomers (same formula) are merged."""
    merged = {}
    for name, text, category in entries:
        parsed = parse_formula(text)
        if not parsed:
            continue
        key = (tuple(sorted(parsed[0].items())), parsed[1])
        item = merged.setdefault(key, {"names": [], "category": category})
        if str(name) not in item["names"]:
            item["names"].append(str(name))
    rows = []
    for (items, cation), item in merged.items():
        neutral = dict(items)
        names = item["names"]
        species = " / ".join(names[:4]) + (f" (+{len(names) - 4})" if len(names) > 4 else "")
        if cation:
            keys = ("M+",) if mode == "positive" else ()
        else:
            keys = MET_ADDUCTS[mode]
        for key in keys:
            if key.startswith("H-H2O") and not neutral.get("O"):
                continue
            label, delta, sign, prior = ADDUCTS[key]
            ion = dict(neutral)
            for e, k in delta.items():
                ion[e] = ion.get(e, 0) + k
            rows.append((mono_mass(ion) - sign * ELECTRON, species, item["category"], 0, 0,
                         label, prior, formula_str(neutral), tuple(sorted(ion.items()))))
    lib = pd.DataFrame(rows, columns=["mz", "species", "lipid_class", "carbons", "db",
                                      "adduct", "prior", "formula", "ion"])
    return lib.sort_values("mz", kind="stable").reset_index(drop=True)


def cluster_peaks(mz, intensity, gap_ppm=5.0):
    """Merge points closer than gap_ppm: intensity-weighted m/z, summed intensity."""
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    keep = intensity > 0
    mz, intensity = mz[keep], intensity[keep]
    if mz.size == 0:
        return mz, intensity
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order]
    starts = np.flatnonzero(np.r_[True, np.diff(mz) > mz[1:] * gap_ppm * 1e-6])
    total = np.add.reduceat(intensity, starts)
    return np.add.reduceat(mz * intensity, starts) / total, total


def _find(mz, intensity, target, tol_ppm):
    """(summed intensity, m/z of the most intense peak) within tol_ppm of target."""
    tol = target * tol_ppm * 1e-6
    lo, hi = np.searchsorted(mz, [target - tol, target + tol])
    if hi <= lo:
        return 0.0, None
    return float(intensity[lo:hi].sum()), float(mz[lo + np.argmax(intensity[lo:hi])])


def _looks_like_isotope(mz, intensity, i, tol_ppm):
    """True when the peak is explained by the 13C isotope of a lighter peak."""
    below, _ = _find(mz, intensity, mz[i] - C13, tol_ppm * 1.5)
    expected = below * (mz[i] / 18.0) * 0.0108      # lipids: ~1 carbon per 18 Da
    return below > 0 and intensity[i] <= 1.3 * expected


def annotate(mz, intensity, library, tol_ppm=10.0, min_rel_intensity=0.5,
             shift_ppm=0.0, max_alternatives=4, progress=None):
    """Annotate a peak list. Returns one row per annotated monoisotopic peak."""
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    if mz.size == 0 or library.empty:
        return pd.DataFrame()
    mz = mz * (1 - shift_ppm * 1e-6)
    order = np.argsort(mz)
    mz, intensity = mz[order], intensity[order]
    base = intensity.max()
    noise = base * min_rel_intensity / 100.0
    lib_mz = library["mz"].to_numpy()
    recs = library.to_dict("records")

    hits = []
    _cand = np.flatnonzero(intensity >= noise)
    _step = max(1, len(_cand) // 50)
    for _n, i in enumerate(_cand):
        if progress is not None and _n % _step == 0:
            progress(_n / len(_cand), f"peak {_n + 1}/{len(_cand)}")
        if _looks_like_isotope(mz, intensity, i, tol_ppm):
            continue
        tol = mz[i] * tol_ppm * 1e-6
        lo, hi = np.searchsorted(lib_mz, [mz[i] - tol, mz[i] + tol])
        for j in range(lo, hi):
            c = recs[j]
            ratio, shift = isotope_pattern(dict(c["ion"]))
            obs = [_find(mz, intensity, c["mz"] + shift[k], tol_ppm * 1.5)[0] for k in (1, 2)]
            # Type II overlap: M+2 of the species with one more double bond
            prev = _find(mz, intensity, mz[i] - 2.01565, tol_ppm)[0]
            overlap = min(1.0, prev * ratio[2] / intensity[i])
            m0 = max(intensity[i] * (1 - overlap), intensity[i] * 0.2)
            floor = noise * 0.2
            if m0 * ratio[1] < floor:
                iso, r1 = 0.5, np.nan              # isotopes below noise: not assessable
            else:
                r1 = obs[0] / intensity[i]
                iso = float(np.exp(-0.5 * (np.log(max(r1, 1e-6) / ratio[1]) / 0.35) ** 2))
                if m0 * ratio[2] >= floor:
                    # a missing M+2 is penalised, an excess may be another lipid
                    short = min(1.0, (obs[1] / intensity[i]) / ratio[2])
                    iso *= 0.6 + 0.4 * short
            ppm = (mz[i] - c["mz"]) / c["mz"] * 1e6
            mass = float(np.exp(-0.5 * (ppm / (tol_ppm / 2.0)) ** 2))
            score = 0.55 * mass + 0.35 * iso + 0.10 * c["prior"]
            if c["lipid_class"] not in ("SM", "Cer", "HexCer") and c["carbons"] % 2:
                score -= 0.10                      # odd chains are less frequent
            hits.append(dict(
                peak=int(i), mz_obs=float(mz[i]), intensity=float(intensity[i]),
                rel_intensity=float(intensity[i] / base * 100), species=c["species"],
                lipid_class=c["lipid_class"], carbons=c["carbons"], db=c["db"],
                adduct=c["adduct"], formula=c["formula"], mz_theo=float(c["mz"]),
                ppm=float(ppm), iso_score=float(iso), m1_obs=float(r1),
                m1_theo=float(ratio[1]), m2_overlap=float(overlap), score=float(score),
                ion=c["ion"]))
    if not hits:
        return pd.DataFrame()

    hits = pd.DataFrame(hits)
    # Support: same neutral species seen with several adducts
    support = hits[hits["iso_score"] >= 0.4].groupby("species")["adduct"].nunique()
    hits["n_adducts"] = hits["species"].map(support).fillna(0).astype(int)
    hits["score"] = (hits["score"] + 0.08 * (hits["n_adducts"] >= 2)).clip(0, 1)

    out = []
    for _, group in hits.sort_values("score", ascending=False).groupby("peak", sort=False):
        best = group.iloc[0].to_dict()
        alt = group.iloc[1:]
        close = alt[alt["score"] >= best["score"] - 0.10]
        best["alternatives"] = "; ".join(
            f"{r.species} {r.adduct} ({r.ppm:+.1f} ppm)"
            for r in alt.head(max_alternatives).itertuples())
        good_mass = abs(best["ppm"]) <= tol_ppm / 2
        if good_mass and best["iso_score"] >= 0.7 and (best["n_adducts"] >= 2 or close.empty):
            best["confidence"] = "High"
        elif best["iso_score"] >= 0.5 or best["n_adducts"] >= 2:
            best["confidence"] = "Medium"
        else:
            best["confidence"] = "Low"
        out.append(best)
    return (pd.DataFrame(out).sort_values("mz_obs").reset_index(drop=True)
            .drop(columns="peak"))


def quantify(annotations, spectra, tol_ppm=10.0, shift_ppm=0.0):
    """File x lipid intensity table (monoisotopic peak of each annotation)."""
    names = annotations["species"] + " " + annotations["adduct"]
    rows = []
    for name, cls, mz, intensity in spectra:
        row = {"File": name, "Class": cls}
        for label, target in zip(names, annotations["mz_obs"]):
            row[label] = _find(np.asarray(mz) * (1 - shift_ppm * 1e-6),
                               np.asarray(intensity), target, tol_ppm)[0]
        rows.append(row)
    return pd.DataFrame(rows)
