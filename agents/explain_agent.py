"""
Agent Explicabilité : rend chaque décision lisible pour le radiologue.

- une image : coupe en fenêtre cérébrale + carte de chaleur de la zone suspecte
  (carte d'anomalie du moteur règles, ou Grad-CAM du moteur CNN) ;
- une phrase de synthèse qui cite les éléments image ET texte qui ont compté.
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def brain_window(hu, center=40, width=80):
    lo, hi = center - width / 2, center + width / 2
    return np.clip((hu - lo) / (hi - lo), 0, 1)


class ExplainAgent:
    name = "Agent Explicabilité"

    def overlay_png(self, hu, anomaly_map, title="") -> bytes:
        fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=110)
        ax.imshow(brain_window(hu), cmap="gray")
        if anomaly_map is not None and anomaly_map.max() > 0:
            m = anomaly_map / anomaly_map.max()
            ax.imshow(np.ma.masked_less(m, 0.2), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ys, xs = np.nonzero(m > 0.5)
            if len(xs):
                pad = 8
                ax.add_patch(plt.Rectangle((xs.min() - pad, ys.min() - pad),
                                           np.ptp(xs) + 2 * pad, np.ptp(ys) + 2 * pad,
                                           fill=False, ec="#22d3ee", lw=1.4))
        ax.text(4, 250, "D", color="w", fontsize=9)   # droite du patient
        ax.text(244, 250, "G", color="w", fontsize=9)
        ax.set_title(title, fontsize=9, color="white")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="black")
        plt.close(fig)
        return buf.getvalue()

    def plain_png(self, hu) -> bytes:
        return self.overlay_png(hu, None)

    def rationale(self, img, clin, prio) -> str:
        parts = []
        if img.finding == "hemorrhage":
            area = f" ({img.area_cm2} cm² sur la coupe)" if img.area_cm2 else ""
            parts.append(f"hémorragie {img.subtype} {img.location}{area}")
        elif img.finding == "ischemia":
            parts.append(f"hypodensité {img.location} évocatrice d'ischémie")
        else:
            parts.append("pas d'anomalie visible sur la coupe")
        if clin.focal_deficit:
            parts.append("déficit focal (" + ", ".join(s for s in clin.symptoms[:2]) + ")")
        if clin.onset_minutes is not None:
            h, m = divmod(clin.onset_minutes, 60)
            parts.append(f"début il y a {h} h {m:02d}" if h else f"début il y a {m} min")
        if clin.gcs is not None and clin.gcs < 15:
            parts.append(f"Glasgow {clin.gcs}")
        if clin.anticoagulated:
            parts.append("sous anticoagulant")
        return f"{prio.level.capitalize()} : " + ", ".join(parts) + "."
