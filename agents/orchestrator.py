"""
Orchestrateur : coordonne les agents et garde une trace de chaque étape.

Flux pour un patient :
  1. Agent Imagerie      → anomalie, localisation, carte d'anomalie
  2. Agent Texte         → symptômes, délai, antécédents, Glasgow
  3. Agent Priorisation  → niveau (critique / urgent / routine) + règles déclenchées
  4. Agent Explicabilité → image annotée + phrase de justification
  5. Radiologue          → valide ou corrige (human-in-the-loop), décision journalisée
"""
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .clinical_text_agent import ClinicalTextAgent
from .explain_agent import ExplainAgent
from .imaging_agent import ImagingAgent
from .priority_agent import LEVELS, PriorityAgent


@dataclass
class TriageResult:
    patient_id: str
    arrival_time: str
    report: str
    imaging: dict
    clinical: dict
    priority: dict
    rationale: str
    trace: list = field(default_factory=list)
    hu: np.ndarray = field(default=None, repr=False)
    anomaly_map: np.ndarray = field(default=None, repr=False)
    ground_truth: str = ""

    @property
    def level(self):
        return self.priority["level"]

    def to_json(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("hu", "anomaly_map")}
        return d


class Orchestrator:
    def __init__(self, decisions_path="decisions_radiologue.json"):
        self.imaging = ImagingAgent()
        self.text = ClinicalTextAgent()
        self.priority = PriorityAgent()
        self.explain = ExplainAgent()
        self.decisions_path = decisions_path

    def _step(self, trace, agent, fn, summary):
        t = time.perf_counter()
        out = fn()
        trace.append({"agent": agent, "ms": round((time.perf_counter() - t) * 1000, 1),
                      "output": summary(out)})
        return out

    def run_case(self, case: dict, data_dir: str) -> TriageResult:
        trace = []
        arrival = datetime.fromisoformat(case["arrival_time"])
        hu = np.load(os.path.join(data_dir, case["image_file"]))

        img = self._step(trace, self.imaging.name, lambda: self.imaging.analyze(hu),
                         lambda f: f"{f.finding} (p={f.probability}) {f.location}".strip())
        clin = self._step(trace, self.text.name, lambda: self.text.extract(case["report"], arrival),
                          lambda c: f"symptômes={c.symptoms}, délai={c.onset_minutes} min, "
                                    f"GCS={c.gcs}, risques={c.risk_factors}")
        prio = self._step(trace, self.priority.name, lambda: self.priority.decide(img, clin),
                          lambda p: f"{p.level} (score {p.score}) — {len(p.rules)} règle(s)")
        why = self._step(trace, self.explain.name, lambda: self.explain.rationale(img, clin, prio),
                         lambda s: s)
        return TriageResult(
            patient_id=case["patient_id"], arrival_time=case["arrival_time"],
            report=case["report"], imaging=img.to_dict(), clinical=clin.to_dict(),
            priority=prio.to_dict(), rationale=why, trace=trace, hu=hu,
            anomaly_map=img.anomaly_map, ground_truth=case.get("ground_truth", ""),
        )

    def run_worklist(self, cases_file: str):
        data_dir = os.path.dirname(cases_file)
        with open(cases_file, encoding="utf-8") as f:
            cases = json.load(f)
        return [self.run_case(c, data_dir) for c in cases]

    @staticmethod
    def sort_worklist(results):
        """Tri : niveau d'abord, puis score, puis ancienneté d'arrivée."""
        return sorted(results, key=lambda r: (-LEVELS.index(r.level),
                                              -r.priority["score"], r.arrival_time))

    # ---- human-in-the-loop -------------------------------------------------
    def load_decisions(self):
        if os.path.exists(self.decisions_path):
            with open(self.decisions_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def record_decision(self, patient_id, ai_level, final_level, comment=""):
        d = self.load_decisions()
        d[patient_id] = {"ai_level": ai_level, "final_level": final_level,
                         "agreed": ai_level == final_level, "comment": comment,
                         "timestamp": datetime.now().isoformat(timespec="seconds")}
        with open(self.decisions_path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        return d
