"""Registre central `MODELES` : enregistrement, suppression, sélection."""
import re
import threading

from models.arima import ModeleARIMA
from models.base import ModelePrevision
from models.classiques import CLASSIQUES
from models.gru import ModeleGRU
from models.lstm import ModeleLSTM
from models.rnn import ModeleRNN
from models.sarima import ModeleSARIMA
from services.preprocessing import ErreurDonnees

MODELES = {}
_verrou = threading.RLock()


def enregistrer(nom, classe, parametres=None, libelle=None, remplacer=False):
    """Ajoute un modèle (éventuellement une variante préréglée d'une classe)."""
    if not isinstance(nom, str) or not re.fullmatch(r"[a-z0-9_]{1,40}", nom):
        raise ErreurDonnees("Nom invalide : lettres minuscules, chiffres et « _ » (40 caractères au plus).")
    if not (isinstance(classe, type) and issubclass(classe, ModelePrevision)):
        raise ErreurDonnees("Le modèle doit hériter de ModelePrevision.")
    if parametres is not None and not isinstance(parametres, dict):
        raise ErreurDonnees("« parametres » doit être un objet JSON.")
    classe(**(parametres or {}))          # valide les paramètres préréglés
    with _verrou:
        if nom in MODELES and not remplacer:
            raise ErreurDonnees(f"Le modèle « {nom} » existe déjà.")
        MODELES[nom] = {
            "classe": classe,
            "parametres": dict(parametres or {}),
            "libelle": str(libelle or classe.libelle)[:60],
        }


def supprimer(nom):
    with _verrou:
        if MODELES.pop(nom, None) is None:
            raise ErreurDonnees(f"Modèle inconnu : {nom}.")


def creer(nom, parametres=None):
    """Instancie le modèle demandé avec ses préréglages puis `parametres`."""
    with _verrou:
        entree = MODELES.get(nom)
    if entree is None:
        raise ErreurDonnees(f"Modèle inconnu : {nom}.")
    if parametres is not None and not isinstance(parametres, dict):
        raise ErreurDonnees("« parametres » doit être un objet JSON.")
    modele = entree["classe"](**{**entree["parametres"], **(parametres or {})})
    modele.libelle = entree["libelle"]
    return modele


def lister():
    with _verrou:
        entrees = list(MODELES.items())
    liste = []
    for nom, entree in entrees:
        description = entree["classe"].description()
        description.update(nom=nom, libelle=entree["libelle"], base=entree["classe"].nom)
        for parametre in description["parametres"]:
            parametre["defaut"] = entree["parametres"].get(parametre["nom"], parametre["defaut"])
        liste.append(description)
    return liste


CLASSES_DE_BASE = {
    c.nom: c for c in [ModeleRNN, ModeleLSTM, ModeleGRU, ModeleARIMA, ModeleSARIMA, *CLASSIQUES]
}


def reinitialiser():
    with _verrou:
        MODELES.clear()
        for nom, classe in CLASSES_DE_BASE.items():
            enregistrer(nom, classe)


reinitialiser()
