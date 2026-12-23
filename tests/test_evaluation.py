import numpy as np
import pytest

from services.evaluation import calculer_metriques, classer
from services.forecasting import comparer, stabilite
from services.preprocessing import ErreurDonnees


def test_metriques_calculees_a_la_main():
    m = calculer_metriques([10, 20], [8, 24])          # erreurs : 2 et -4
    assert m["ME"] == -1 and m["MAE"] == 3 and m["MSE"] == 10
    assert m["RMSE"] == pytest.approx(np.sqrt(10))
    assert m["MAPE"] == pytest.approx(20)


def test_mape_avec_zeros_et_manquants():
    assert calculer_metriques([0, 0], [1, 1])["MAPE"] is None
    assert calculer_metriques([10, np.nan], [9, 5])["MAE"] == 1


def test_classement():
    r = classer([
        {"m": "a", "metriques": {"ME": -5}}, {"m": "b", "metriques": None},
        {"m": "c", "metriques": {"ME": 1}},
    ], "ME")
    assert [(x["m"], x["rang"]) for x in r] == [("c", 1), ("a", 2), ("b", None)]
    with pytest.raises(ErreurDonnees):
        classer([], "R2")


def test_comparaison_signale_un_echec_sans_bloquer(serie):
    r = comparer(serie, ["naif", "arima", "rnn"], {"rnn": {"fenetre": 100}})
    assert r["resultats"][-1]["modele"] == "rnn" and r["resultats"][-1]["erreur"]
    assert [x["rang"] for x in r["resultats"]] == [1, 2, None]


def test_stabilite(serie):
    r = stabilite(serie, "gru", [1, 2], {"epoques": 5})
    assert len(r["essais"]) == 2 and r["statistiques"]["RMSE"]["ecart_type"] >= 0
    assert r["essais"][0]["previsions"] != r["essais"][1]["previsions"]
    with pytest.raises(ErreurDonnees):
        stabilite(serie, "arima", [1, 2])
    with pytest.raises(ErreurDonnees):
        stabilite(serie, "gru", [1, 1])
