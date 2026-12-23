"""Orchestration : prévision, évaluation, comparaison et stabilité."""
import time

import numpy as np

import config
from models import registry
from models.base import entier
from services.evaluation import METRIQUES, classer
from services.preprocessing import ErreurDonnees, dates_futures, separer


def _dates(index):
    return [d.strftime("%Y-%m-%d") for d in index]


def valeurs_json(serie):
    return [None if np.isnan(v) else float(v) for v in serie.to_numpy(dtype=float)]


def prevoir(serie, nom, parametres=None, horizon=config.HORIZON):
    """Prévision du futur : le modèle apprend sur toute la série observée."""
    modele = registry.creer(nom, parametres)
    horizon = entier("horizon", horizon, 1, config.MAX_HORIZON)
    modele.entrainer(serie)
    sortie = modele.predire(horizon)
    sortie.update(
        modele=nom, libelle=modele.libelle, parametres=modele.p,
        dates=_dates(dates_futures(serie, horizon)),
        pertes=getattr(modele, "pertes", None),
        converge=getattr(modele, "converge", None),
    )
    return sortie


def evaluer(serie, nom, parametres=None, taille_test=config.TAILLE_TEST):
    """Évaluation sur les dernières observations, jamais vues à l'apprentissage."""
    modele = registry.creer(nom, parametres)
    train, test = separer(serie, entier("taille_test", taille_test, 1, config.MAX_HORIZON))
    sortie = modele.evaluer(train, test)
    sortie.update(
        modele=nom, libelle=modele.libelle, parametres=modele.p,
        dates=_dates(test.index), reel=valeurs_json(test),
    )
    return sortie


def comparer(serie, noms=None, parametres=None, taille_test=config.TAILLE_TEST, critere="RMSE"):
    """Compare les modèles sur le même découpage et les classe."""
    if critere not in METRIQUES:
        raise ErreurDonnees(f"Critère inconnu : {critere}.")
    noms = list(registry.MODELES) if noms is None else noms
    if not isinstance(noms, list) or not noms or not all(isinstance(n, str) for n in noms):
        raise ErreurDonnees("Sélectionnez au moins un modèle.")
    parametres = parametres or {}
    if not isinstance(parametres, dict):
        raise ErreurDonnees("« parametres » doit être un objet JSON.")
    taille_test = entier("taille_test", taille_test, 1, config.MAX_HORIZON)
    train, test = separer(serie, taille_test)

    resultats = []
    for nom in dict.fromkeys(noms):
        debut = time.perf_counter()
        ligne = {"modele": nom, "libelle": nom}
        try:
            modele = registry.creer(nom, parametres.get(nom))
            ligne["libelle"] = modele.libelle
            ligne.update(modele.evaluer(train, test))
        except ErreurDonnees as exc:
            # Un modèle inapplicable est signalé sans bloquer les autres.
            ligne.update(erreur=str(exc), metriques=None, previsions=None)
        ligne["duree"] = round(time.perf_counter() - debut, 3)
        resultats.append(ligne)

    return {
        "critere": critere,
        "dates": _dates(test.index),
        "reel": valeurs_json(test),
        "taille_apprentissage": len(train),
        "taille_test": taille_test,
        "resultats": classer(resultats, critere),
    }


def stabilite(serie, nom, graines, parametres=None, taille_test=config.TAILLE_TEST):
    """Réentraîne un réseau avec plusieurs graines et mesure la dispersion."""
    if not isinstance(graines, list) or not 2 <= len(graines) <= config.MAX_GRAINES:
        raise ErreurDonnees(f"Indiquez entre 2 et {config.MAX_GRAINES} graines.")
    graines = [entier("graine", g, 0, 2**31 - 1) for g in graines]
    if len(set(graines)) != len(graines):
        raise ErreurDonnees("Les graines doivent être différentes.")
    if "graine" not in registry.creer(nom).parametres:
        raise ErreurDonnees("Le test de stabilité concerne les modèles RNN, LSTM et GRU.")

    essais = []
    for graine in graines:
        sortie = evaluer(serie, nom, {**(parametres or {}), "graine": graine}, taille_test)
        essais.append({"graine": graine, "previsions": sortie["previsions"], "metriques": sortie["metriques"]})

    statistiques = {}
    for metrique in METRIQUES:
        valeurs = [e["metriques"][metrique] for e in essais if e["metriques"][metrique] is not None]
        if not valeurs:
            continue
        statistiques[metrique] = {
            "moyenne": float(np.mean(valeurs)),
            "ecart_type": float(np.std(valeurs, ddof=1)) if len(valeurs) > 1 else 0.0,
            "min": float(np.min(valeurs)),
            "max": float(np.max(valeurs)),
        }
    rmse = statistiques["RMSE"]
    cv = 100 * rmse["ecart_type"] / rmse["moyenne"] if rmse["moyenne"] else 0.0
    return {
        "modele": nom, "dates": sortie["dates"], "reel": sortie["reel"],
        "essais": essais, "statistiques": statistiques, "coefficient_variation": cv,
    }
