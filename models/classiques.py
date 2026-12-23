"""Méthodes de prévision de référence."""
import warnings

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

from models.base import ModelePrevision
from services.preprocessing import ErreurDonnees


class _Classique(ModelePrevision):
    famille = "Méthode classique"


class Naif(_Classique):
    nom, libelle = "naif", "Naïf"

    def _entrainer(self, valeurs):
        self.dernier = valeurs[-1]

    def _predire(self, horizon):
        return np.full(horizon, self.dernier), None


class NaifSaisonnier(_Classique):
    nom, libelle = "naif_saisonnier", "Naïf saisonnier"
    parametres = {"periode": (None, "entier", 1, 52)}

    def _entrainer(self, valeurs):
        s = self.p["periode"]
        if len(valeurs) < s:
            raise ErreurDonnees(f"Il faut au moins {s} observations.")
        self.saison = valeurs[-s:]

    def _predire(self, horizon):
        return np.resize(self.saison, horizon), None


class MoyenneMobile(_Classique):
    nom, libelle = "moyenne_mobile", "Moyenne mobile"
    parametres = {"ordre": (3, "entier", 1, 104)}

    def _entrainer(self, valeurs):
        if len(valeurs) < self.p["ordre"]:
            raise ErreurDonnees("L'ordre dépasse le nombre d'observations.")
        self.moyenne = valeurs[-self.p["ordre"]:].mean()

    def _predire(self, horizon):
        return np.full(horizon, self.moyenne), None


class RegressionSaisonniere(_Classique):
    """Moindres carrés : y_t = a + b*t + effet de la saison."""
    nom, libelle = "regression", "Régression tendance + saison"
    parametres = {"periode": (None, "entier", 1, 52)}

    def _matrice(self, t):
        s = self.p["periode"]
        colonnes = [np.ones(len(t)), t.astype(float)]
        colonnes += [(t % s == k).astype(float) for k in range(1, s)]
        return np.column_stack(colonnes)

    def _entrainer(self, valeurs):
        if len(valeurs) < self.p["periode"] + 2:
            raise ErreurDonnees("Données insuffisantes pour la régression saisonnière.")
        self.n = len(valeurs)
        self.coefficients = np.linalg.lstsq(self._matrice(np.arange(self.n)), valeurs, rcond=None)[0]

    def _predire(self, horizon):
        return self._matrice(np.arange(self.n, self.n + horizon)) @ self.coefficients, None


class _Lissage(_Classique):
    def _ajuster(self, construire):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.resultat = construire().fit()
        except Exception as exc:
            raise ErreurDonnees(f"{self.libelle} : ajustement impossible ({exc}).") from exc

    def _predire(self, horizon):
        return self.resultat.forecast(horizon), None


class LissageSimple(_Lissage):
    nom, libelle = "lissage_simple", "Lissage exponentiel simple"

    def _entrainer(self, valeurs):
        self._ajuster(lambda: SimpleExpSmoothing(valeurs, initialization_method="estimated"))


class Holt(_Lissage):
    nom, libelle = "holt", "Holt (tendance)"

    def _entrainer(self, valeurs):
        self._ajuster(lambda: ExponentialSmoothing(valeurs, trend="add", initialization_method="estimated"))


class HoltWinters(_Lissage):
    nom, libelle = "holt_winters", "Holt-Winters additif"
    parametres = {"periode": (None, "entier", 2, 52)}

    def _entrainer(self, valeurs):
        s = self.p["periode"]
        if s < 2 or len(valeurs) < 2 * s:
            raise ErreurDonnees("Holt-Winters exige au moins deux saisons complètes.")
        self._ajuster(lambda: ExponentialSmoothing(
            valeurs, trend="add", seasonal="add", seasonal_periods=s,
            initialization_method="estimated",
        ))


CLASSIQUES = [Naif, NaifSaisonnier, MoyenneMobile, LissageSimple, Holt, HoltWinters, RegressionSaisonniere]
