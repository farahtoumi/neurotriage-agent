# NeuroTriage Agent 🧠

**BrainAgenticthon 2026 — ACIT'2026, Sousse**

Système multi-agents qui analyse les scanners cérébraux et les comptes rendus cliniques
aux urgences, puis classe les patients par niveau d'urgence (critique, urgent, routine),
avec une justification visuelle et textuelle. Le radiologue garde la décision finale.

> ⚠️ Prototype de recherche. Les données de démonstration sont **synthétiques**
> (scanners simulés et comptes rendus fictifs). Ne pas utiliser pour un diagnostic.

---

## 1. Lancer la démo (5 minutes)

```bash
pip install -r requirements.txt
python data/generate_demo.py      # crée 10 patients de démonstration
streamlit run app.py              # ouvre le tableau de bord dans le navigateur
```

Version ligne de commande, sans interface :

```bash
python run_pipeline.py
```

## 2. Architecture

```
 Scanner (HU) ──► Agent Imagerie ──────┐
                                       ├──► Agent Priorisation ──► Agent Explicabilité ──► Tableau de bord
 Compte rendu ──► Agent Texte clinique ┘     (règles + score)      (carte de chaleur          │
                                                                     + phrase)                 ▼
                          Orchestrateur : coordonne, chronomètre, garde la trace     Radiologue valide / corrige
                                                                                     → decisions_radiologue.json
```

| Fichier | Rôle |
|---|---|
| `agents/imaging_agent.py` | Détecte hémorragie (hyperdensité) et ischémie (asymétrie gauche/droite), localise, mesure la surface. Bascule automatiquement sur le CNN si `models/rsna_resnet18.pt` existe. |
| `agents/clinical_text_agent.py` | Extrait symptômes (avec négation), délai depuis le début, anticoagulants, Glasgow. |
| `agents/priority_agent.py` | Règles médicales explicites (fenêtre de thrombolyse 4 h 30, Glasgow ≤ 8, anticoagulant…) + score 0-100 pour ordonner. |
| `agents/explain_agent.py` | Carte de chaleur sur l'image + phrase de justification. |
| `agents/orchestrator.py` | Enchaîne les agents, journalise chaque étape, enregistre les décisions du radiologue. |
| `app.py` | Tableau de bord Streamlit. |
| `training/` | Préparation RSNA, entraînement ResNet18, inférence + Grad-CAM. |

## 3. Les 10 patients de démonstration

| Patient | Situation | Ce que la démo montre |
|---|---|---|
| P003 | Hémorragie + hémiplégie, sous AVK, 50 min | Fusion image + texte, alerte anticoagulant |
| P010 | Hémorragie, Glasgow 7 | Règle « coma » |
| P007 | Hématome sous-dural après chute, sous apixaban | Sous-type reconnu à la forme |
| P005 | Ischémie visible, 1 h 35 | Fenêtre de thrombolyse → critique |
| **P008** | **Ischémie précoce quasi invisible, découverte au réveil** | **L'image seule rate le cas, l'agent texte le rattrape** |
| autres | Cas normaux | Aucune fausse alerte |

Résultat sur la démo : 5/5 pathologies classées urgentes ou critiques, 0 fausse alerte.
L'attente moyenne d'un cas critique passe de ~37 min (ordre d'arrivée) à ~10 min
(hypothèse : 7 min de lecture par examen).

## 4. Scénario de démo pour le pitch (2 minutes)

1. **Désactivez** « Trier par NeuroTriage » : c'est la file actuelle, par ordre d'arrivée.
   L'hémorragie de P010 attend en 10ᵉ position.
2. **Activez** le tri : les 4 cas critiques passent en tête. Montrez l'indicateur
   « Attente moyenne d'un cas critique » (−26 min).
3. Cliquez sur **P003** : carte de chaleur, phrase de justification, règles déclenchées.
4. Cliquez sur **P008** : « l'image ne montre rien, mais le patient a un déficit focal au
   réveil ». C'est l'argument central du multimodal.
5. **Test en direct** : dans le compte rendu de P005, remplacez « il y a 1h35 » par
   « il y a 6h00 », puis « Relancer les agents ». Le cas passe de critique à urgent car il
   sort de la fenêtre de thrombolyse. Laissez un membre du jury proposer la modification.
6. **Validez** une décision en tant que radiologue : l'IA assiste, l'humain décide.

## 5. Passer aux vraies données (RSNA)

Le plus simple est un **notebook Kaggle** avec GPU (gratuit, 30 h par semaine). Les
données de la compétition s'y attachent sans téléchargement.

1. Sur Kaggle : *New Notebook* → *Add Input* → « RSNA Intracranial Hemorrhage Detection ».
   Activez *Accelerator : GPU T4*.
2. Copiez le dossier du projet (ou faites `git clone` de votre dépôt).
3. Exécutez :

```bash
pip install pydicom
R=/kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection
python -m training.prepare_rsna --dicom_dir $R/stage_2_train --labels $R/stage_2_train.csv \
       --out data/rsna_png --n 20000
python -m training.train_rsna --data data/rsna_png --epochs 4
```

4. Téléchargez `models/rsna_resnet18.pt` et placez-le dans `models/` du projet.
   L'Agent Imagerie l'utilise automatiquement (la barre latérale affiche « CNN ResNet18 »)
   et la carte de chaleur devient un Grad-CAM.

Les chemins Kaggle peuvent varier : vérifiez-les dans le panneau *Input* du notebook.
Notez l'AUC, la sensibilité et la spécificité affichées à chaque époque : ce sont les
chiffres à mettre dans le pitch.

## 6. Limites à annoncer honnêtement au jury

- Démo sur données synthétiques ; validation clinique non faite.
- Analyse coupe par coupe (2D), pas encore du volume 3D.
- Comptes rendus fictifs : pas de jeu public apparié image + texte en accès rapide.
- Les seuils des règles sont à valider avec un neurologue.

## 7. Aller plus loin

- **Agent Texte avec LLM** : remplacer les règles par un modèle de langage qui renvoie le
  même JSON (`symptoms`, `onset_minutes`, `gcs`, `risk_factors`). Gardez les règles comme
  garde-fou : si les deux divergent, le cas est signalé au radiologue.
- **Apprentissage continu** : les corrections dans `decisions_radiologue.json` servent de
  nouvelles étiquettes.
- **IRM** : ajouter un agent ISLES (AVC ischémique) ou BraTS (tumeurs).
- **Intégration** : lecture DICOM depuis le PACS de l'hôpital (protocole DICOMweb).
