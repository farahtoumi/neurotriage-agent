"""
Agent Priorisation : fusionne image + texte en un niveau d'urgence.

Le score combine :
  - des RÈGLES MÉDICALES explicites (inspirées des recommandations AVC),
    qui fixent le niveau minimal : critique / urgent / routine ;
  - un SCORE CONTINU 0-100 qui ordonne les patients à l'intérieur d'un même niveau.

Chaque règle déclenchée est conservée : c'est la justification lue par le radiologue.
Seuils (à faire valider par un neurologue) :
  - fenêtre de thrombolyse IV : 4 h 30 après le début des symptômes
  - fenêtre de thrombectomie : jusqu'à 24 h chez des patients sélectionnés
"""
from dataclasses import dataclass, field

LEVELS = ["routine", "urgent", "critique"]
THROMBOLYSIS_MIN = 270      # 4 h 30
THROMBECTOMY_MIN = 24 * 60


@dataclass
class Priority:
    level: str
    score: int
    rules: list = field(default_factory=list)

    def to_dict(self):
        return dict(self.__dict__)


class PriorityAgent:
    name = "Agent Priorisation"

    def decide(self, img, clin) -> Priority:
        level = 0
        rules = []

        def bump(to, why):
            nonlocal level
            level = max(level, to)
            rules.append(why)

        onset = clin.onset_minutes
        if img.finding == "hemorrhage" and img.probability >= 0.5:
            bump(2, f"Hémorragie {img.subtype} suspectée à l'image (p = {img.probability:.2f})")
            if clin.anticoagulated:
                rules.append("Patient sous anticoagulant : risque d'aggravation, antagonisation à discuter")
        if img.finding == "ischemia" and img.probability >= 0.5:
            if onset is not None and onset <= THROMBOLYSIS_MIN:
                bump(2, f"Ischémie suspectée dans la fenêtre de thrombolyse ({onset} min < 4 h 30)")
            else:
                bump(1, "Ischémie suspectée hors fenêtre de thrombolyse : avis neurovasculaire")
        if clin.gcs is not None and clin.gcs <= 8:
            bump(2, f"Glasgow {clin.gcs}/15 : coma, protection des voies aériennes")
        if clin.focal_deficit:
            if onset is not None and onset <= THROMBOLYSIS_MIN:
                bump(2, f"Déficit neurologique focal depuis {onset} min : alerte AVC (fenêtre de thrombolyse)")
            elif clin.wake_up_stroke or (onset is not None and onset <= THROMBECTOMY_MIN):
                bump(1, "Déficit focal hors fenêtre de thrombolyse : éligibilité à la thrombectomie à évaluer")
            else:
                bump(1, "Déficit neurologique focal")
            if img.finding == "none":
                rules.append("Image sans anomalie visible mais clinique évocatrice : "
                             "une ischémie précoce peut être invisible au scanner, IRM conseillée")
        if clin.gcs is not None and 9 <= clin.gcs <= 13:
            bump(1, f"Glasgow {clin.gcs}/15 : altération de la conscience")
        if clin.anticoagulated and "chute" in clin.symptoms:
            bump(1, "Chute sous anticoagulant : risque d'hématome")
        if not rules:
            rules.append("Aucun critère d'urgence image ou clinique")

        # score continu pour ordonner dans un même niveau
        s = 0.0
        if img.finding == "hemorrhage":
            s += 40 * img.probability + min(img.area_cm2, 10) * 1.5
        elif img.finding == "ischemia":
            s += 25 * img.probability
        s += 3 * clin.severity
        if clin.gcs is not None:
            s += (15 - clin.gcs) * 3.5
        if onset is not None and clin.focal_deficit:
            s += max(0, 15 * (1 - onset / THROMBOLYSIS_MIN))  # plus c'est récent, plus c'est pressé
        if clin.anticoagulated:
            s += 5
        base = {0: 0, 1: 35, 2: 70}[level]
        score = int(base + round(29 * min(s, 120) / 120))  # 0..29 dans le niveau
        return Priority(LEVELS[level], score, rules)
