"""
NeuroTriage Agent — tableau de bord radiologue.

Lancer :  streamlit run app.py
"""
import os
from dataclasses import replace
from datetime import datetime

import pandas as pd
import streamlit as st

from agents.orchestrator import Orchestrator

ROOT = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(ROOT, "data", "demo", "cases.json")
READ_MIN = 7  # durée moyenne de lecture d'un examen par le radiologue (hypothèse)

LEVEL_STYLE = {
    "critique": ("#dc2626", "🔴 CRITIQUE"),
    "urgent": ("#ea580c", "🟠 URGENT"),
    "routine": ("#16a34a", "🟢 ROUTINE"),
}

st.set_page_config(page_title="NeuroTriage Agent", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.badge {display:inline-block;padding:2px 10px;border-radius:12px;color:white;font-weight:600;font-size:0.85rem}
.why {border-left:4px solid #6366f1;padding:8px 12px;background:rgba(99,102,241,.08);border-radius:4px}
.small {font-size:0.85rem;opacity:.8}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ état
@st.cache_resource
def get_orchestrator():
    if not os.path.exists(CASES):
        import subprocess, sys
        subprocess.run([sys.executable, os.path.join(ROOT, "data", "generate_demo.py")], check=True)
    return Orchestrator(decisions_path=os.path.join(ROOT, "decisions_radiologue.json"))


orch = get_orchestrator()
if "results" not in st.session_state:
    st.session_state.results = {r.patient_id: r for r in orch.run_worklist(CASES)}
results = st.session_state.results


def badge(level):
    color, label = LEVEL_STYLE[level]
    return f'<span class="badge" style="background:{color}">{label}</span>'


def waits(order):
    """Attente (min) avant lecture pour chaque patient, selon l'ordre de la file."""
    return {r.patient_id: i * READ_MIN for i, r in enumerate(order)}


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.title("🧠 NeuroTriage Agent")
    st.caption("Triage multi-agents des scanners cérébraux aux urgences")
    sorted_view = st.toggle("Trier par NeuroTriage", value=True,
                            help="Désactivé : ordre d'arrivée (fonctionnement actuel des urgences)")
    st.divider()
    st.markdown("**Agents**")
    st.markdown("1. 🩻 Imagerie : détection et localisation\n"
                "2. 📝 Texte clinique : symptômes, délai, antécédents\n"
                "3. ⚖️ Priorisation : règles médicales + score\n"
                "4. 🔍 Explicabilité : carte de chaleur + justification\n"
                "5. 👩‍⚕️ Radiologue : validation finale")
    st.divider()
    engine = orch.imaging.engine
    st.caption(f"Moteur imagerie : **{'CNN ResNet18 (RSNA)' if engine == 'cnn' else 'règles de densité (démo)'}**")
    st.caption("⚠️ Prototype de recherche. Données synthétiques. Ne pas utiliser pour un diagnostic.")
    if st.button("Réinitialiser la démo"):
        st.session_state.clear()
        if os.path.exists(orch.decisions_path):
            os.remove(orch.decisions_path)
        st.rerun()

# ------------------------------------------------------------------ indicateurs
fifo = sorted(results.values(), key=lambda r: r.arrival_time)
triaged = orch.sort_worklist(results.values())
order = triaged if sorted_view else fifo
w_fifo, w_tri = waits(fifo), waits(triaged)
crit = [r for r in results.values() if r.level == "critique"]

st.subheader("File de lecture — Urgences neuroradiologie")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Examens en attente", len(results))
c2.metric("Cas critiques", len(crit))
c3.metric("Cas urgents", sum(r.level == "urgent" for r in results.values()))
if crit:
    avg_f = sum(w_fifo[r.patient_id] for r in crit) / len(crit)
    avg_t = sum(w_tri[r.patient_id] for r in crit) / len(crit)
    c4.metric("Attente moyenne d'un cas critique", f"{avg_t:.0f} min",
              delta=f"{avg_t - avg_f:.0f} min vs ordre d'arrivée", delta_color="inverse",
              help=f"Hypothèse : {READ_MIN} min de lecture par examen")

# ------------------------------------------------------------------ file d'attente
decisions = orch.load_decisions()
rows = []
for i, r in enumerate(order, 1):
    d = decisions.get(r.patient_id)
    rows.append({
        "Rang": i,
        "Patient": r.patient_id,
        "Arrivée": datetime.fromisoformat(r.arrival_time).strftime("%H:%M"),
        "Niveau IA": LEVEL_STYLE[r.level][1],
        "Score": r.priority["score"],
        "Justification": r.rationale.split(" : ", 1)[-1],
        "Attente (min)": (w_tri if sorted_view else w_fifo)[r.patient_id],
        "Radiologue": ("✅ validé" if d["agreed"] else f"✏️ → {d['final_level']}") if d else "en attente",
    })
df = pd.DataFrame(rows)
sel = st.dataframe(
    df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
    column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
                   "Justification": st.column_config.TextColumn(width="large")},
)
picked = sel.selection.rows[0] if sel and sel.selection.rows else 0
r = order[picked]

# ------------------------------------------------------------------ détail patient
st.divider()
st.markdown(f"### Patient {r.patient_id} &nbsp; {badge(r.level)} &nbsp; "
            f"<span class='small'>score {r.priority['score']}/100</span>", unsafe_allow_html=True)
st.markdown(f"<div class='why'>{r.rationale}</div>", unsafe_allow_html=True)
st.write("")

col_img, col_txt = st.columns([1.15, 1])
with col_img:
    a, b = st.columns(2)
    a.image(orch.explain.plain_png(r.hu), caption="Scanner (fenêtre cérébrale)", width="stretch")
    b.image(orch.explain.overlay_png(r.hu, r.anomaly_map), caption="Zone justifiant la décision",
            width="stretch")
    im = r.imaging
    if im["finding"] != "none":
        area = f"{im['area_cm2']} cm², " if im["area_cm2"] else ""
        name = {"hemorrhage": "hémorragie", "ischemia": "ischémie"}[im["finding"]]
        st.markdown(f"**Agent Imagerie** : {name} {im['subtype']}, {im['location']}, "
                    f"{area}confiance {im['probability']:.0%}")
    else:
        st.markdown("**Agent Imagerie** : aucune anomalie détectée sur cette coupe")

with col_txt:
    st.markdown("**Compte rendu clinique** (modifiable pour tester les agents en direct)")
    new_report = st.text_area("report", r.report, height=150, label_visibility="collapsed",
                              key=f"rep_{r.patient_id}")
    if st.button("🔄 Relancer les agents sur ce compte rendu"):
        case = {"patient_id": r.patient_id, "arrival_time": r.arrival_time,
                "image_file": f"{r.patient_id}.npy", "report": new_report,
                "ground_truth": r.ground_truth}
        st.session_state.results[r.patient_id] = orch.run_case(case, os.path.dirname(CASES))
        st.rerun()
    c = r.clinical
    onset = "inconnu" if c["onset_minutes"] is None else f"{c['onset_minutes'] // 60} h {c['onset_minutes'] % 60:02d}"
    st.markdown(
        f"**Agent Texte clinique**\n"
        f"- Symptômes : {', '.join(c['symptoms']) or '—'}\n"
        f"- Déficit focal : {'oui' if c['focal_deficit'] else 'non'}"
        f"{' (constaté au réveil)' if c['wake_up_stroke'] else ''}\n"
        f"- Délai depuis le début : {onset}\n"
        f"- Glasgow : {c['gcs'] if c['gcs'] is not None else '—'}/15\n"
        f"- Antécédents à risque : {', '.join(c['risk_factors']) or '—'}")

st.markdown("**Agent Priorisation : règles déclenchées**")
for rule in r.priority["rules"]:
    st.markdown(f"- {rule}")

with st.expander("Trace de l'orchestrateur (raisonnement pas à pas)"):
    for step in r.trace:
        st.markdown(f"**{step['agent']}** · {step['ms']} ms  \n`{step['output']}`")

# ------------------------------------------------------------------ validation radiologue
st.markdown("#### 👩‍⚕️ Décision du radiologue")
levels = ["critique", "urgent", "routine"]
v1, v2, v3 = st.columns([1, 2, 1])
final = v1.selectbox("Niveau final", levels, index=levels.index(r.level), key=f"lvl_{r.patient_id}")
comment = v2.text_input("Commentaire", key=f"com_{r.patient_id}",
                        placeholder="ex. : artefact de mouvement, faux positif")
v3.write("")
v3.write("")
if v3.button("Enregistrer", type="primary", width="stretch"):
    orch.record_decision(r.patient_id, r.level, final, comment)
    st.success("Décision enregistrée. Les corrections servent à améliorer le modèle.")
    st.rerun()

if decisions:
    agree = sum(d["agreed"] for d in decisions.values())
    st.caption(f"Accord radiologue / IA : {agree}/{len(decisions)} décisions "
               f"({agree / len(decisions):.0%}). Journal : decisions_radiologue.json")
