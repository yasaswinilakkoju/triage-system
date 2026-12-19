"""Multilingual Hinglish/Indic text normalization and chronic medication/condition parser."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

UNINFORMATIVE_EXACT = {
    "", "-", "--", "---", ".", "..", "...", "....", "?", "??", "???",
    "na", "n/a", "nan", "none", "nil", "opd", "opd ticket", "same",
    "check", "checkup", "check up", "xx", "xxx", "asdf", "test",
    "dikhana hai", "dr ko dikhana hai", "doctor ko dikhana hai",
    "doctor se milna hai", "pt lang not understood", "patient not able to explain",
    "language not understood", "kuch nahi", "pata nahi",
}

SEMANTIC_RULES: list[tuple[str, list[str]]] = [
    ("SYM_CHEST", [
        "chest pain", "pain in chest", "chest heaviness", "chest tightness", "pressure in chest",
        "seene mein dard", "chhati mein dard", "chhati", "seene", "छाती", "सीने",
        "buke byatha", "buke", "nenju vali", "chaati noppi", "chhatit dukh", "left arm", "left hand",
        "radiating", "ghabrahat", "kangaru", "bechaini", "pasina", "sweating",
    ]),
    ("SYM_GAS_EPIGASTRIC", [
        "gas", "acidity", "pet mein gas", "pet bhari", "kadupulo manta", "khatti dakar", "heartburn",
    ]),
    ("SYM_BREATH", [
        "breathless", "breathing", "shortness of breath", "cannot breathe", "gasping",
        "saans", "साँस", "pasli chal", "shash", "shnai", "dam phool", "phool rahi", "wheez", "choking",
    ]),
    ("SYM_STROKE", [
        "face droop", "face deviated", "mouth tilted", "muh tedha", "munh tedha", "मुँह टेढ़ा",
        "slurred", "zubaan", "paralysis", "lakwa", "one side", "ek side", "ek taraf",
        "haath pair nahi", "utha nahi", "weakness one",
    ]),
    ("SYM_SENSORIUM", [
        "unconscious", "not responding", "unresponsive", "behosh", "hosh nahi", "बेहोश",
        "confused", "drowsy", "lethargic", "pehchaan nahi", "sust", "neend mein", "blackout", "faint", "chakkar", "giddiness",
    ]),
    ("SYM_SEIZURE", [
        "fits", "jhatke", "झटके", "convuls", "seizure", "mirgi", "daura", "aankhen upar",
    ]),
    ("SYM_BLEED", [
        "bleeding", "blood", "khoon", "खून", "रक्त", "ulti mein khoon", "khoon ki ulti",
        "black stool", "kaali tatti", "kaala paikhana", "gums", "masood", "nose bleed", "nakseer",
    ]),
    ("SYM_POISON_SNAKE", [
        "poison", "pesticide", "insecticide", "zeher", "ज़हर", "keede", "keetnashak", "कीटनाशक",
        "kerosene", "mitti ka tel", "rat poison", "chuha", "overdose", "tablets kha", "goliyan kha",
        "snake", "saanp", "saap", "paamu", "paambu", "shaap", "साँप",
        "scorpion", "bichhu", "bichhoo", "vinchu", "बिच्छू",
    ]),
    ("SYM_PREG", [
        "pregnan", "garbh", "pet se", "delivery", "prasav", "प्रसव", "period miss", "missed period",
        "mahina", "baby movement", "bacche ki halchal", "harkat kam", "blurred vision", "dhundhla",
        "swelling face", "soojan", "anc", "trimester",
    ]),
    ("SYM_FEVER", [
        "fever", "bukhar", "bukhaar", "बुखार", "tap", "jwara", "jwar", "garam", "body hot",
        "chills", "thand lag", "kampkampi",
    ]),
    ("SYM_DEHYDRATION", [
        "loose motion", "diarrhoea", "diarrhea", "dast", "paikhana", "vomit", "ulti", "vaanthulu",
        "paani nahi", "doodh nahi", "peshab kam", "urine kam", "sunken", "neerasam", "kamzori",
    ]),
    ("SYM_TRAUMA_BURNS", [
        "accident", "rta", "hit by", "truck", "bike", "fell from", "chhat se gir", "ped se gir",
        "head injury", "sar mein chot", "fracture", "haddi toot", "burn", "burnt", "jal gay",
        "acid", "tezaab", "chuna", "lime", "vision loss", "dikhna band",
    ]),
    ("SYM_SUICIDE_PSYCH", [
        "suicide", "end life", "marne ka", "marne ke", "मरने", "jeena nahi", "quarrel", "jhagda",
        "aggressive", "violent", "breaking things", "hearing voices", "aawaz", "threatening",
    ]),
    ("SYM_ABDOMEN", [
        "pet dard", "pet mein dard", "stomach pain", "abdominal pain", "hard belly", "kadak",
        "appendi", "right lower", "stone", "pathri", "hernia", "testicular", "andkosh", "gote",
    ]),
    ("SYM_MILD_UNDER", [
        "thoda", "halka", "bas dawai", "sirf", "mild", "minor", "routine", "refill", "certificate", "chashma",
    ]),
    ("SYM_DRAMATIC_OVER", [
        "emergency!", "bahut tez", "mar jaunga", "jaldi dekho", "turant", "taratari",
    ]),
]

COMORBIDITY_PATTERNS: dict[str, list[str]] = {
    "has_diabetes": [
        "sugar", "dm", "dm2", "t2dm", "madhumeh", "diabet", "glucochand", "metformin",
        "glimepiride", "insulin", "insuchand", "gliclazide", "sitagliptin",
    ],
    "has_insulin": ["insulin", "insuchand"],
    "has_hypertension": [
        "bp", "htn", "hypertension", "amlodipine", "amlochand", "losartan",
        "telmisartan", "telmichand", "atenolol", "ramipril", "enalapril",
    ],
    "has_cardiac": [
        "heart", "ihd", "cad", "old mi", "angioplasty", "dil ki", "stent",
        "aspirin", "atorvastatin", "cardichand", "clopidogrel", "isosorbide", "furosemide",
    ],
    "has_respiratory": [
        "asthma", "dama", "copd", "bronchitis", "saans ki bimari", "smoker", "beedi",
        "smoking", "salbutamol", "budesonide", "tiotropium", "asthachand", "respichand",
        "inhaler", "pump", "nebulis", "rotacap",
    ],
    "has_epilepsy": [
        "mirgi", "epilepsy", "seizure", "fits ki", "phenytoin", "levetiracetam", "valproate",
    ],
    "has_tb": ["tb", "att", "4fdc", "hrze", "koch", "dots", "purani khansi"],
    "has_ckd": ["ckd", "kidney"],
    "has_chemo": ["chemo", "cancer"],
    "has_thyroid": ["thyroid", "thyroxine", "thyrochand"],
    "has_preg_supps": ["ifa", "iron", "folic acid"],
}


def clean_text_basic(text: Any) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip().lower()
    # Collapse extreme character repetitions (e.g., "kooo" -> "koo", "meinnn" -> "meinn")
    s = re.sub(r"([a-z])\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s)
    return s


def is_uninformative_complaint(text: Any) -> bool:
    raw = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text).strip().lower()
    norm = re.sub(r"\s+", " ", raw)
    if norm in UNINFORMATIVE_EXACT:
        return True
    stripped = re.sub(r"[^a-z0-9\u0900-\u097f]", "", norm)
    return len(stripped) <= 1


def enrich_complaint_text(text: Any) -> str:
    """Return normalized complaint augmented with multilingual clinical semantic tags."""
    s = clean_text_basic(text)
    if not s:
        return "__EMPTY_COMPLAINT__"
    tags = []
    for tag, kws in SEMANTIC_RULES:
        if any(kw in s for kw in kws):
            tags.append(f"__{tag}__")
    # Also collapse double letters into a second copy to catch typos like "bukhaar" vs "bukhar"
    s_dedup = re.sub(r"([a-z])\1+", r"\1", s)
    parts = [s]
    if s_dedup != s:
        parts.append(s_dedup)
    if tags:
        parts.append(" ".join(tags))
    return " ".join(parts)


def parse_comorbidities_and_meds(df: pd.DataFrame) -> pd.DataFrame:
    """Extract structured chronic condition & medication flags plus combined normalized text."""
    cond = df["known_conditions"].fillna("").astype(str).map(clean_text_basic)
    med = df["current_medications"].fillna("").astype(str).map(clean_text_basic)
    cc = df["chief_complaint"].fillna("").astype(str).map(clean_text_basic)
    combined = (cond + " ; " + med).str.strip()

    out = pd.DataFrame(index=df.index)
    out["uninformative_complaint"] = df["chief_complaint"].map(is_uninformative_complaint).astype(int)
    out["complaint_len"] = cc.str.len().astype(int)
    out["complaint_words"] = cc.str.split().str.len().astype(int)
    out["has_exclaim_or_caps"] = (
        df["chief_complaint"].fillna("").astype(str).str.contains(r"!|[A-Z]{4,}", regex=True)
    ).astype(int)

    for col, kws in COMORBIDITY_PATTERNS.items():
        pattern = "|".join(re.escape(k) for k in kws)
        out[col] = combined.str.contains(pattern, regex=True).astype(int)

    out["n_comorbidities"] = (
        out["has_diabetes"]
        + out["has_hypertension"]
        + out["has_cardiac"]
        + out["has_respiratory"]
        + out["has_epilepsy"]
        + out["has_tb"]
        + out["has_ckd"]
        + out["has_chemo"]
    )
    out["has_any_chronic_med"] = (
        (med != "")
        & ~med.isin(["nil", "-", "none", "koi dawai nahi", "no medicine", "don't know name"])
    ).astype(int)

    # Explicit semantic signals from complaint
    for tag, kws in SEMANTIC_RULES:
        pattern = "|".join(re.escape(k) for k in kws)
        out[f"txt_{tag.lower()}"] = cc.str.contains(pattern, regex=True).astype(int)

    out["enriched_complaint"] = df["chief_complaint"].map(enrich_complaint_text)
    out["enriched_history"] = ("COND: " + cond + " MED: " + med).str.strip()
    return out
