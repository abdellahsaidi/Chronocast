"""Métriques d'erreur et classement des modèles (erreur e = réel - prévu)."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from services.preprocessing import ErreurDonnees

METRIQUES = ("ME", "MAE", "MSE", "RMSE", "MAPE")


def calculer_metriques(reel, prevu):
    reel = np.asarray(reel, dtype=float)
    prevu = np.asarray(prevu, dtype=float)
    if reel.shape != prevu.shape or reel.size == 0:
        raise ErreurDonnees("Les séries réelle et prévue doivent avoir la même taille non nulle.")
    observes = np.isfinite(reel)          # les valeurs de test manquantes sont ignorées
    reel, prevu = reel[observes], prevu[observes]
    if reel.size == 0 or not np.isfinite(prevu).all():
        raise ErreurDonnees("Évaluation impossible : valeurs non finies.")
    erreurs = reel - prevu
    mse = float(mean_squared_error(reel, prevu))
    non_nuls = reel != 0                  # MAPE non définie lorsque la valeur réelle est nulle
    mape = float(np.mean(np.abs(erreurs[non_nuls] / reel[non_nuls])) * 100) if non_nuls.any() else None
    return {
        "ME": float(np.mean(erreurs)),
        "MAE": float(mean_absolute_error(reel, prevu)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAPE": mape,
    }


def classer(resultats, critere="RMSE"):
    """Ajoute un rang à chaque résultat ; les échecs sont placés à la fin."""
    if critere not in METRIQUES:
        raise ErreurDonnees(f"Critère inconnu : {critere}. Choix : {', '.join(METRIQUES)}.")

    def cle(resultat):
        metriques = resultat.get("metriques") or {}
        valeur = metriques.get(critere)
        if valeur is None:
            return (1, 0.0)
        return (0, abs(valeur))           # |ME| : un biais nul est le meilleur

    ordonnes = sorted(resultats, key=cle)
    for rang, resultat in enumerate(ordonnes, start=1):
        resultat["rang"] = rang if cle(resultat)[0] == 0 else None
    return ordonnes
