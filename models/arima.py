"""ARIMA(p, d, q) avec Statsmodels et intervalle de confiance à 95 %."""
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config
from models.base import ModelePrevision
from services.preprocessing import ErreurDonnees


class ModeleARIMA(ModelePrevision):
    nom = "arima"
    libelle = "ARIMA"
    famille = "Statistique"
    parametres = {
        "p": (1, "entier", 0, 12),
        "d": (1, "entier", 0, 2),
        "q": (1, "entier", 0, 12),
    }

    def ordre_saisonnier(self):
        return (0, 0, 0, 0)

    def _entrainer(self, valeurs):
        ordre = (self.p["p"], self.p["d"], self.p["q"])
        P, D, Q, s = self.ordre_saisonnier()
        # Observations nécessaires : retards, différenciations et paramètres.
        requis = ordre[1] + D * s + max(ordre[0] + P * s, ordre[2] + Q * s) + sum((ordre[0], ordre[2], P, Q)) + 3
        if len(valeurs) < max(requis, 8):
            raise ErreurDonnees(
                f"Données insuffisantes pour {self.libelle} : {len(valeurs)} observations, "
                f"au moins {max(requis, 8)} nécessaires."
            )
        # Une constante n'est ajoutée que sans différenciation (moyenne non nulle).
        tendance = "c" if ordre[1] + D == 0 else "n"
        try:
            with warnings.catch_warnings(record=True) as alertes:
                warnings.simplefilter("always")
                self.resultat = SARIMAX(
                    np.asarray(valeurs, dtype=float), order=ordre,
                    seasonal_order=(P, D, Q, s), trend=tendance,
                ).fit(disp=False, maxiter=200)
        except Exception as exc:
            raise ErreurDonnees(f"{self.libelle} : ajustement impossible ({exc}).") from exc
        self.converge = bool(self.resultat.mle_retvals.get("converged", True))
        self.avertissements = sorted({str(a.message) for a in alertes})

    def _predire(self, horizon):
        prevision = self.resultat.get_forecast(steps=horizon)
        intervalle = prevision.conf_int(alpha=1 - config.NIVEAU_CONFIANCE)
        return prevision.predicted_mean, intervalle
