import io

import numpy as np
import pandas as pd
import pytest

import config
from services.preprocessing import (
    ErreurDonnees, NormalisationMinMax, charger_serie, completer, creer_fenetres,
    dates_futures, separer, valider_serie,
)


def tableau(valeurs, dates=None):
    dates = dates if dates is not None else pd.date_range("2021-01-01", periods=len(valeurs), freq="MS")
    return pd.DataFrame({"date": dates, "valeur": valeurs})


def test_jeu_exemple():
    s = charger_serie(config.FICHIER_EXEMPLE)
    assert len(s) == 60 and s.isna().sum() == 0 and s.attrs["frequence"] == "MS"
    assert str(s.index[0].date()) == "2020-01-01" and str(s.index[-1].date()) == "2024-12-01"


def test_csv_francais():
    texte = "Date;Valeur\n" + "".join(f"01/{m:02d}/2021;{m},5\n" for m in range(1, 13))
    s = charger_serie(texte.encode(), "v.csv")
    assert s.iloc[1] == 2.5 and s.index[1] == pd.Timestamp("2021-02-01")


def test_excel():
    tampon = io.BytesIO()
    tableau(range(12)).to_excel(tampon, index=False)
    assert len(charger_serie(tampon.getvalue(), "v.xlsx")) == 12


@pytest.mark.parametrize("valeurs", [["a"] * 10, [np.inf] * 10, [1.0] * 5, [np.nan] * 10])
def test_valeurs_invalides(valeurs):
    with pytest.raises(ErreurDonnees):
        valider_serie(tableau(valeurs))


def test_dates_invalides_et_doublons():
    with pytest.raises(ErreurDonnees):
        valider_serie(tableau(range(10), ["xx"] * 10))
    with pytest.raises(ErreurDonnees):
        valider_serie(tableau(range(10), ["2021-01-01"] * 10))


def test_format_et_colonnes_refuses():
    with pytest.raises(ErreurDonnees):
        charger_serie(b"a", "v.txt")
    with pytest.raises(ErreurDonnees):
        valider_serie(pd.DataFrame({"jour": [1], "montant": [2]}))


def test_periode_absente_devient_manquante():
    s = valider_serie(tableau(range(12)).drop(index=5))
    assert len(s) == 12 and np.isnan(s.iloc[5])
    assert completer(s).iloc[5] == pytest.approx(5)


def test_separation_chronologique_sans_fuite():
    valeurs = [float(i) for i in range(20)]
    valeurs[13] = np.nan                       # dernière valeur d'apprentissage
    valeurs[14:] = [1000.0] * 6                # le test ne doit rien influencer
    train, test = separer(valider_serie(tableau(valeurs)), 6)
    assert train.index.max() < test.index.min()
    assert train.iloc[-1] == 12.0              # recopie du passé, pas d'interpolation avec le test
    assert len(train) == 14 and len(test) == 6


def test_separation_insuffisante(serie):
    with pytest.raises(ErreurDonnees):
        separer(serie, 45)


def test_normalisation_aller_retour():
    n = NormalisationMinMax().ajuster([10, 20, 30])
    assert n.transformer([10, 20, 30]).tolist() == [0, 0.5, 1]
    assert n.inverser(n.transformer([5, 50])).tolist() == pytest.approx([5, 50])


def test_normalisation_serie_constante():
    n = NormalisationMinMax().ajuster([7, 7])
    assert n.inverser(n.transformer([7])).tolist() == [7]


def test_fenetres_glissantes():
    X, y = creer_fenetres([1, 2, 3, 4, 5], 3)
    assert X.tolist() == [[1, 2, 3], [2, 3, 4]] and y.tolist() == [4, 5]
    with pytest.raises(ErreurDonnees):
        creer_fenetres([1, 2], 3)


def test_dates_futures(serie):
    assert [str(d.date()) for d in dates_futures(serie, 2)] == ["2024-01-01", "2024-02-01"]
