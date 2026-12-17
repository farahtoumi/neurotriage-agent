"""
Agent Texte clinique : extrait du compte rendu les informations utiles au triage.

- symptômes neurologiques (avec gestion simple de la négation : "pas de déficit")
- délai depuis le début des symptômes (heure de début ou "il y a X")
- antécédents à risque (anticoagulants, HTA, fibrillation auriculaire...)
- score de Glasgow

Moteur par défaut : règles (regex), déterministe et explicable.
Extension possible : remplacer `extract` par un appel à un LLM avec une sortie JSON
au même format (voir README, section "Aller plus loin").
"""
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


# mot-clé normalisé -> (libellé affiché, poids de gravité 1..3)
SYMPTOMS = {
    "hemiplegie": ("hémiplégie", 3),
    "deficit moteur": ("déficit moteur", 3),
    "faiblesse du bras": ("faiblesse d'un membre", 2),
    "aphasie": ("aphasie", 3),
    "trouble du langage": ("trouble du langage", 3),
    "dysarthrie": ("dysarthrie", 2),
    "paralysie faciale": ("paralysie faciale", 2),
    "coup de tonnerre": ("céphalée en coup de tonnerre", 3),
    "cephalee brutale": ("céphalée brutale", 3),
    "troubles de la conscience": ("trouble de la conscience", 3),
    "confusion": ("confusion", 2),
    "somnolence": ("somnolence", 2),
    "vomissements": ("vomissements", 1),
    "chute": ("chute", 1),
    "traumatisme cranien": ("traumatisme crânien", 1),
    "vertiges": ("vertiges", 1),
    "cephalees": ("céphalées", 1),
}
FOCAL = {"hémiplégie", "déficit moteur", "faiblesse d'un membre", "aphasie",
         "trouble du langage", "dysarthrie", "paralysie faciale"}

RISK_FACTORS = {
    "avk": "anticoagulant (AVK)", "warfarine": "anticoagulant (AVK)",
    "apixaban": "anticoagulant (AOD)", "rivaroxaban": "anticoagulant (AOD)",
    "dabigatran": "anticoagulant (AOD)", "hta": "hypertension",
    "fibrillation auriculaire": "fibrillation auriculaire", "diabete": "diabète",
    "dyslipidemie": "dyslipidémie", "tabac": "tabagisme",
}

NEGATIONS = ("pas de ", "sans ", "absence de ", "aucun ")


@dataclass
class ClinicalInfo:
    symptoms: list = field(default_factory=list)
    focal_deficit: bool = False
    severity: int = 0                 # somme des poids
    onset_minutes: int | None = None  # délai début → arrivée
    onset_source: str = ""
    risk_factors: list = field(default_factory=list)
    anticoagulated: bool = False
    gcs: int | None = None
    wake_up_stroke: bool = False

    def to_dict(self):
        return dict(self.__dict__)


class ClinicalTextAgent:
    name = "Agent Texte clinique"

    def extract(self, report: str, arrival: datetime) -> ClinicalInfo:
        t = _norm(report)
        info = ClinicalInfo()

        # --- symptômes (ignorés s'ils sont précédés d'une négation dans la même proposition)
        for key, (label, w) in SYMPTOMS.items():
            for m in re.finditer(re.escape(key), t):
                clause = re.split(r"[,.;:]", t[: m.start()])[-1]
                if any(n in clause for n in NEGATIONS):
                    continue
                if label == "céphalée brutale" and "céphalée en coup de tonnerre" in info.symptoms:
                    break
                if label not in info.symptoms:
                    info.symptoms.append(label)
                    info.severity += w
                break
        info.focal_deficit = any(s in FOCAL for s in info.symptoms)
        info.wake_up_stroke = "au reveil" in t

        # --- délai depuis le début
        m = re.search(r"il y a (\d+)\s*h\s*(\d{2})?", t)
        if m:
            info.onset_minutes = int(m.group(1)) * 60 + int(m.group(2) or 0)
            info.onset_source = m.group(0)
        else:
            m = re.search(r"il y a (\d+)\s*min", t)
            if m:
                info.onset_minutes = int(m.group(1))
                info.onset_source = m.group(0)
            else:
                m = re.search(r"debut des symptomes a (\d{1,2})h(\d{2})", t)
                if m:
                    start = arrival.replace(hour=int(m.group(1)), minute=int(m.group(2)))
                    delta = (arrival - start).total_seconds() / 60
                    if delta < 0:
                        delta += 24 * 60  # la veille
                    info.onset_minutes = int(delta)
                    info.onset_source = m.group(0)

        # --- antécédents
        for key, label in RISK_FACTORS.items():
            if re.search(r"\b" + re.escape(key) + r"\b", t) and label not in info.risk_factors:
                info.risk_factors.append(label)
        info.anticoagulated = any("anticoagulant" in r for r in info.risk_factors)

        # --- Glasgow
        m = re.search(r"glasgow a (\d{1,2})", t)
        if m:
            info.gcs = int(m.group(1))
        return info
