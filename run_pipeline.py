"""
Exécute NeuroTriage en ligne de commande et affiche la file triée.

Usage :  python run_pipeline.py [chemin/vers/cases.json]
"""
import json
import sys
from datetime import datetime

from agents.orchestrator import Orchestrator

ICON = {"critique": "[CRITIQUE]", "urgent": "[URGENT]  ", "routine": "[routine] "}


def main():
    cases = sys.argv[1] if len(sys.argv) > 1 else "data/demo/cases.json"
    orch = Orchestrator()
    results = orch.run_worklist(cases)

    print("\n=== File d'attente dans l'ordre d'arrivée ===")
    for r in results:
        print(f"  {datetime.fromisoformat(r.arrival_time):%H:%M}  {r.patient_id}")

    print("\n=== File triée par NeuroTriage Agent ===")
    for i, r in enumerate(orch.sort_worklist(results), 1):
        print(f"{i:2d}. {ICON[r.level]} {r.patient_id}  score {r.priority['score']:3d}  {r.rationale}")

    # évaluation sur la démo (vérité terrain synthétique)
    should_be_flagged = {"hemorrhage_ip", "subdural", "ischemia", "ischemia_early"}
    tp = sum(r.ground_truth in should_be_flagged and r.level != "routine" for r in results)
    pos = sum(r.ground_truth in should_be_flagged for r in results)
    fp = sum(r.ground_truth == "normal" and r.level != "routine" for r in results)
    print(f"\nSensibilité (pathologie classée urgente ou critique) : {tp}/{pos}"
          f" — faux positifs sur cas normaux : {fp}")

    with open("triage_results.json", "w", encoding="utf-8") as f:
        json.dump([r.to_json() for r in orch.sort_worklist(results)], f, ensure_ascii=False, indent=2)
    print("Résultats détaillés : triage_results.json")


if __name__ == "__main__":
    main()
