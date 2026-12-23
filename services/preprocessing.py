"""Chargement, validation, normalisation, fenêtres glissantes et découpage."""
import io
from pathlib import Path

import numpy as np
import pandas as pd

import config


class ErreurDonnees(ValueError):
    """Erreur provoquée par des données ou des paramètres invalides."""


# Fréquences reconnues : code pandas -> (libellé, période saisonnière usuelle)
FREQUENCES = {
    "D": ("quotidienne", 7),
    "W": ("hebdomadaire", 52),
    "MS": ("mensuelle", 12),
    "QS": ("trimestrielle", 4),
    "YS": ("annuelle", 1),
}


def lire_fichier(source, nom_fichier=None):
    """Lit un fichier CSV ou Excel (chemin ou contenu binaire) en DataFrame."""
    nom = str(nom_fichier or source)
    extension = Path(nom).suffix.lower()
    if extension not in (".csv", ".xlsx"):
        raise ErreurDonnees("Format non pris en charge : utilisez un fichier .csv ou .xlsx.")
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        if extension == ".xlsx":
            return pd.read_excel(source)
        contenu = source.read() if hasattr(source, "read") else Path(source).read_bytes()
        try:
            texte = contenu.decode("utf-8-sig")
        except UnicodeDecodeError:
            texte = contenu.decode("latin-1")
        # Le séparateur est déduit de la ligne d'en-tête (CSV français : « ; »).
        entete = texte.split("\n", 1)[0]
        separateur = max([",", ";", "\t"], key=entete.count)
        return pd.read_csv(io.StringIO(texte), sep=separateur, dtype=str)
    except ErreurDonnees:
        raise
    except Exception as exc:
        raise ErreurDonnees(f"Fichier illisible : {exc}") from exc


def _analyser_dates(colonne):
    if pd.api.types.is_datetime64_any_dtype(colonne):
        return colonne
    textes = colonne.astype(str).str.strip()
    iso = textes.str.match(r"^\d{4}-\d{1,2}(-\d{1,2})?([ T].*)?$")
    if iso.all():
        return pd.to_datetime(textes, format="ISO8601", errors="coerce")
    return pd.to_datetime(textes, dayfirst=True, format="mixed", errors="coerce")


def _analyser_valeurs(colonne):
    """Convertit en nombres ; les cellules vides deviennent NaN (manquantes)."""
    if pd.api.types.is_numeric_dtype(colonne):
        valeurs = colonne.astype(float)
    else:
        textes = colonne.astype("string").str.strip().str.replace(r"\s", "", regex=True)
        textes = textes.str.replace(",", ".", regex=False)
        vides = textes.isna() | textes.str.lower().isin(["", "na", "nan", "n/a", "null"])
        valeurs = pd.to_numeric(textes.where(~vides), errors="coerce")
        invalides = valeurs.isna() & ~vides
        if invalides.any():
            ligne = int(np.flatnonzero(invalides.to_numpy())[0]) + 2
            raise ErreurDonnees(f"Valeur non numérique à la ligne {ligne} du fichier.")
        valeurs = valeurs.astype(float)
    if np.isinf(valeurs).any():
        raise ErreurDonnees("Les valeurs infinies ne sont pas autorisées.")
    return valeurs


def _detecter_frequence(dates):
    ecart = dates.to_series().diff().median().days
    if ecart == 1:
        return "D"
    if ecart == 7:
        return "W"
    if 28 <= ecart <= 31:
        return "MS"
    if 89 <= ecart <= 92:
        return "QS"
    if 365 <= ecart <= 366:
        return "YS"
    raise ErreurDonnees(
        "Fréquence non reconnue : la série doit être quotidienne, hebdomadaire, "
        "mensuelle, trimestrielle ou annuelle."
    )


def valider_serie(tableau):
    """Valide un DataFrame (colonnes date, valeur) et renvoie une série régulière.

    Les périodes absentes ou les valeurs vides restent à NaN : elles sont
    complétées plus tard, après le découpage, pour éviter toute fuite de données.
    """
    colonnes = {str(c).strip().lower(): c for c in tableau.columns}
    if "date" not in colonnes or "valeur" not in colonnes:
        raise ErreurDonnees("Le fichier doit contenir les colonnes « date » et « valeur ».")
    donnees = tableau[[colonnes["date"], colonnes["valeur"]]].dropna(how="all")
    if len(donnees) > config.MAX_OBSERVATIONS:
        raise ErreurDonnees(f"Trop d'observations (maximum {config.MAX_OBSERVATIONS}).")
    if len(donnees) < 8:
        raise ErreurDonnees("Au moins 8 observations sont nécessaires.")

    dates = _analyser_dates(donnees.iloc[:, 0])
    if dates.isna().any():
        raise ErreurDonnees("Certaines dates sont absentes ou invalides (format conseillé : AAAA-MM-JJ).")
    valeurs = _analyser_valeurs(donnees.iloc[:, 1])
    serie = pd.Series(valeurs.to_numpy(), index=pd.DatetimeIndex(dates).normalize(), name="valeur")
    serie = serie.sort_index()
    if serie.index.has_duplicates:
        raise ErreurDonnees("La série contient des dates en double.")

    frequence = _detecter_frequence(serie.index)
    if frequence in ("MS", "QS", "YS"):
        # Ramène les dates de fin ou de milieu de période au début de période.
        periode = {"MS": "M", "QS": "Q", "YS": "Y"}[frequence]
        serie.index = serie.index.to_period(periode).to_timestamp()
        if serie.index.has_duplicates:
            raise ErreurDonnees("Plusieurs observations tombent dans la même période.")
        calendrier = pd.date_range(serie.index[0], serie.index[-1], freq=frequence)
    else:
        calendrier = pd.date_range(serie.index[0], serie.index[-1], freq="7D" if frequence == "W" else "D")
    if not serie.index.isin(calendrier).all():
        raise ErreurDonnees("Les dates ne sont pas régulièrement espacées.")
    if len(calendrier) > config.MAX_OBSERVATIONS:
        raise ErreurDonnees("La période couverte est trop longue ou trop irrégulière.")
    serie = serie.reindex(calendrier)
    if serie.notna().sum() < 8 or serie.isna().mean() > 0.3:
        raise ErreurDonnees("Trop de valeurs manquantes (maximum 30 %).")
    serie.index.name = "date"
    serie.attrs["frequence"] = frequence
    return serie


def charger_serie(source, nom_fichier=None):
    return valider_serie(lire_fichier(source, nom_fichier))


def frequence_de(serie):
    return serie.attrs.get("frequence") or _detecter_frequence(serie.dropna().index)


def periode_saisonniere(serie):
    return FREQUENCES[frequence_de(serie)][1]


def dates_futures(serie, horizon):
    """Dates des `horizon` périodes qui suivent la fin de la série."""
    frequence = frequence_de(serie)
    pas = "7D" if frequence == "W" else frequence
    return pd.date_range(serie.index[-1], periods=horizon + 1, freq=pas)[1:]


def completer(serie):
    """Interpole les manquants à partir des seules valeurs de la série fournie."""
    resultat = serie.astype(float).interpolate(method="linear").ffill().bfill()
    resultat.attrs.update(serie.attrs)
    return resultat


def separer(serie, taille_test):
    """Découpage chronologique ; l'apprentissage est complété sans voir le test.

    Le test n'est jamais interpolé : ses valeurs manquantes sont ignorées par
    les métriques.
    """
    if not isinstance(taille_test, (int, np.integer)) or taille_test < 1:
        raise ErreurDonnees("La taille du test doit être un entier positif.")
    if len(serie) - taille_test < 8:
        raise ErreurDonnees("Données insuffisantes : il faut au moins 8 observations d'apprentissage.")
    train = completer(serie.iloc[:-taille_test])
    test = serie.iloc[-taille_test:].copy()
    if test.notna().sum() == 0:
        raise ErreurDonnees("L'ensemble de test ne contient aucune valeur observée.")
    return train, test


class NormalisationMinMax:
    """x' = (x - min) / (max - min), min et max appris sur l'apprentissage seul."""

    def __init__(self):
        self.minimum = None
        self.maximum = None

    def ajuster(self, valeurs):
        tableau = np.asarray(valeurs, dtype=float)
        if tableau.size == 0 or not np.isfinite(tableau).all():
            raise ErreurDonnees("Normalisation impossible : valeurs vides ou non finies.")
        self.minimum = float(tableau.min())
        self.maximum = float(tableau.max())
        return self

    @property
    def etendue(self):
        if self.minimum is None:
            raise ErreurDonnees("La normalisation n'a pas été ajustée.")
        # Série constante : on évite la division par zéro.
        return (self.maximum - self.minimum) or 1.0

    def transformer(self, valeurs):
        etendue = self.etendue
        return (np.asarray(valeurs, dtype=float) - self.minimum) / etendue

    def inverser(self, valeurs):
        etendue = self.etendue
        return np.asarray(valeurs, dtype=float) * etendue + self.minimum


def creer_fenetres(valeurs, taille_fenetre):
    """X[i] = valeurs[i : i+L], y[i] = valeurs[i+L]."""
    valeurs = np.asarray(valeurs, dtype=float)
    if taille_fenetre < 1:
        raise ErreurDonnees("La taille de fenêtre doit être positive.")
    if len(valeurs) <= taille_fenetre:
        raise ErreurDonnees(
            f"Données insuffisantes : {len(valeurs)} valeurs pour une fenêtre de {taille_fenetre}."
        )
    X = np.array([valeurs[i:i + taille_fenetre] for i in range(len(valeurs) - taille_fenetre)])
    y = valeurs[taille_fenetre:].copy()
    return X, y
