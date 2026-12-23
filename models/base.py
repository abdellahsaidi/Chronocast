"""Interface commune `ModelePrevision`."""
import copy
from abc import ABC, abstractmethod

import numpy as np

import config
from services.preprocessing import ErreurDonnees, completer, periode_saisonniere


def entier(nom, valeur, minimum, maximum):
    if isinstance(valeur, bool):
        raise ErreurDonnees(f"« {nom} » doit être un entier.")
    try:
        nombre = float(valeur)
    except (TypeError, ValueError):
        raise ErreurDonnees(f"« {nom} » doit être un entier.") from None
    if not nombre.is_integer() or not minimum <= nombre <= maximum:
        raise ErreurDonnees(f"« {nom} » doit être un entier entre {minimum} et {maximum}.")
    return int(nombre)


def reel(nom, valeur, minimum, maximum):
    try:
        nombre = float(valeur)
    except (TypeError, ValueError):
        raise ErreurDonnees(f"« {nom} » doit être un nombre.") from None
    if not minimum <= nombre <= maximum:
        raise ErreurDonnees(f"« {nom} » doit être compris entre {minimum} et {maximum}.")
    return nombre


class ModelePrevision(ABC):
    """Tout modèle : entrainer(serie), predire(horizon), evaluer(train, test).

    Chaque sous-classe déclare `parametres` sous la forme
    {nom: (défaut, type, minimum, maximum)}. Un défaut None signifie
    « période saisonnière déduite de la fréquence des données ».
    """

    nom = ""
    libelle = ""
    famille = ""
    parametres = {}

    def __init__(self, **valeurs):
        inconnus = set(valeurs) - set(self.parametres)
        if inconnus:
            raise ErreurDonnees(f"Paramètre(s) inconnu(s) pour {self.libelle} : {', '.join(sorted(inconnus))}.")
        self.p = {}
        for nom, (defaut, genre, minimum, maximum) in self.parametres.items():
            valeur = valeurs.get(nom, defaut)
            if valeur is None or valeur == "":
                valeur = defaut
            if valeur is not None:
                valeur = (entier if genre == "entier" else reel)(nom, valeur, minimum, maximum)
            self.p[nom] = valeur
        self.serie = None
        self.periode = 1

    def entrainer(self, serie):
        self.periode = periode_saisonniere(serie)
        if "periode" in self.p and self.p["periode"] is None:
            self.p["periode"] = self.periode
        self.serie = completer(serie)
        if len(self.serie) < 4:
            raise ErreurDonnees("Données insuffisantes pour l'apprentissage.")
        self._entrainer(self.serie.to_numpy(dtype=float))
        return self

    def predire(self, horizon=config.HORIZON):
        """Renvoie {"previsions": [...], "ic_inferieur": ..., "ic_superieur": ...}."""
        if self.serie is None:
            raise ErreurDonnees("Le modèle doit être entraîné avant de prévoir.")
        horizon = entier("horizon", horizon, 1, config.MAX_HORIZON)
        previsions, intervalle = self._predire(horizon)
        previsions = np.asarray(previsions, dtype=float)
        if not np.isfinite(previsions).all():
            raise ErreurDonnees(f"{self.libelle} : prévisions non finies, changez les paramètres.")
        resultat = {"previsions": previsions.tolist(), "ic_inferieur": None, "ic_superieur": None}
        if intervalle is not None:
            bornes = np.asarray(intervalle, dtype=float)
            if np.isfinite(bornes).all():
                resultat["ic_inferieur"] = bornes[:, 0].tolist()
                resultat["ic_superieur"] = bornes[:, 1].tolist()
        return resultat

    def evaluer(self, train, test):
        """Entraîne sur `train` uniquement puis mesure l'erreur sur `test`."""
        from services.evaluation import calculer_metriques

        sortie = self.entrainer(train).predire(len(test))
        sortie["metriques"] = calculer_metriques(test.to_numpy(), sortie["previsions"])
        return sortie

    @classmethod
    def description(cls):
        return {
            "nom": cls.nom,
            "libelle": cls.libelle,
            "famille": cls.famille,
            "parametres": copy.deepcopy([
                {"nom": n, "defaut": d, "type": g, "min": mini, "max": maxi}
                for n, (d, g, mini, maxi) in cls.parametres.items()
            ]),
        }

    @abstractmethod
    def _entrainer(self, valeurs):
        """Ajuste le modèle sur les valeurs d'apprentissage."""

    @abstractmethod
    def _predire(self, horizon):
        """Renvoie (prévisions, intervalle (h, 2) ou None)."""
