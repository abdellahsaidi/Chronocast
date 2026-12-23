import numpy as np
import pytest

from models import registry
from models.base import ModelePrevision
from models.classiques import Naif
from services.preprocessing import ErreurDonnees, separer

RAPIDE = {"rnn": {"epoques": 10}, "lstm": {"epoques": 10}, "gru": {"epoques": 10}}


@pytest.mark.parametrize("nom", list(registry.CLASSES_DE_BASE))
def test_tous_les_modeles_prevoient(serie, nom):
    modele = registry.creer(nom, RAPIDE.get(nom))
    assert isinstance(modele, ModelePrevision)
    r = modele.entrainer(serie).predire(6)
    assert len(r["previsions"]) == 6 and np.isfinite(r["previsions"]).all()


@pytest.mark.parametrize("nom", ["rnn", "lstm", "gru"])
def test_reproductibilite(serie, nom):
    def prevoir(graine):
        return registry.creer(nom, {"epoques": 10, "graine": graine}).entrainer(serie).predire(5)["previsions"]
    assert prevoir(1) == prevoir(1)
    assert prevoir(1) != prevoir(2)


def test_prevision_recursive_coherente(serie):
    m = registry.creer("lstm", {"epoques": 10}).entrainer(serie)
    assert m.predire(8)["previsions"][:3] == m.predire(3)["previsions"]


@pytest.mark.parametrize("nom", ["arima", "sarima"])
def test_intervalles_95(serie, nom):
    r = registry.creer(nom).entrainer(serie).predire(12)
    for bas, centre, haut in zip(r["ic_inferieur"], r["previsions"], r["ic_superieur"]):
        assert bas < centre < haut


def test_test_jamais_vu_a_l_apprentissage(serie):
    train, test = separer(serie, 12)
    autre = test * 100
    for nom in ["rnn", "sarima", "holt_winters"]:
        a = registry.creer(nom, RAPIDE.get(nom)).evaluer(train, test)["previsions"]
        b = registry.creer(nom, RAPIDE.get(nom)).evaluer(train, autre)["previsions"]
        assert a == b


@pytest.mark.parametrize("nom, parametres", [
    ("arima", {"p": -1}), ("arima", {"d": 1.5}), ("arima", {"inconnu": 1}),
    ("sarima", {"periode": 1}), ("lstm", {"epoques": 0}), ("lstm", {"taux": "abc"}),
])
def test_parametres_invalides(nom, parametres):
    with pytest.raises(ErreurDonnees):
        registry.creer(nom, parametres)


@pytest.mark.parametrize("nom, parametres", [
    ("sarima", {"P": 3, "periode": 24}), ("lstm", {"fenetre": 60}), ("holt_winters", {"periode": 36}),
])
def test_donnees_insuffisantes(serie, nom, parametres):
    with pytest.raises(ErreurDonnees):
        registry.creer(nom, parametres).entrainer(serie)


def test_prediction_avant_entrainement():
    with pytest.raises(ErreurDonnees):
        registry.creer("naif").predire(3)


def test_registre(serie):
    registry.enregistrer("lstm_large", registry.CLASSES_DE_BASE["lstm"], {"neurones": 64})
    assert registry.creer("lstm_large").p["neurones"] == 64
    with pytest.raises(ErreurDonnees):
        registry.enregistrer("lstm_large", Naif)
    with pytest.raises(ErreurDonnees):
        registry.enregistrer("Nom Invalide", Naif)
    with pytest.raises(ErreurDonnees):
        registry.enregistrer("autre", dict)
    registry.supprimer("lstm_large")
    with pytest.raises(ErreurDonnees):
        registry.creer("lstm_large")
    with pytest.raises(ErreurDonnees):
        registry.supprimer("lstm_large")


def test_interface_abstraite():
    with pytest.raises(TypeError):
        ModelePrevision()
