"""SARIMA(p, d, q)(P, D, Q)s avec Statsmodels."""
from models.arima import ModeleARIMA
from services.preprocessing import ErreurDonnees


class ModeleSARIMA(ModeleARIMA):
    nom = "sarima"
    libelle = "SARIMA"
    parametres = {
        "p": (1, "entier", 0, 6),
        "d": (1, "entier", 0, 2),
        "q": (1, "entier", 0, 6),
        "P": (0, "entier", 0, 3),
        "D": (1, "entier", 0, 1),
        "Q": (1, "entier", 0, 3),
        "periode": (None, "entier", 2, 52),
    }

    def ordre_saisonnier(self):
        s = self.p["periode"]
        if s < 2:
            raise ErreurDonnees("SARIMA exige une période saisonnière d'au moins 2 (précisez « periode »).")
        return (self.p["P"], self.p["D"], self.p["Q"], s)
