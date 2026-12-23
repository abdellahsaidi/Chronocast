import io

import pytest

from app import creer_app


@pytest.fixture
def client():
    app = creer_app()
    app.testing = True
    return app.test_client()


def test_page_et_fichiers_statiques(client):
    assert "Chronocast" in client.get("/").get_data(as_text=True)
    for f in ["app.js", "styles.css", "vendor/chart.umd.min.js"]:
        assert client.get(f"/static/{f}").status_code == 200


def test_donnees_et_pretraitement(client):
    assert client.get("/api/donnees").json["observations"] == 60
    r = client.post("/api/pretraitement", json={}).json
    assert r["apprentissage"]["taille"] == 48 and r["fenetres"]["nombre"] == 36
    assert min(r["train_normalise"]) == 0 and max(r["train_normalise"]) == 1


def test_import_puis_prevision(client):
    csv = "date,valeur\n" + "".join(f"2023-{m:02d}-01,{m * 2}\n" for m in range(1, 13))
    r = client.post("/api/import", data={"fichier": (io.BytesIO(csv.encode()), "a.csv")})
    assert r.status_code == 201
    p = client.post("/api/prevision/naif", json={"jeu": r.json["id"], "horizon": 2}).json
    assert p["previsions"] == [24, 24] and p["dates"] == ["2024-01-01", "2024-02-01"]


@pytest.mark.parametrize("nom", ["rnn", "lstm", "gru", "arima", "sarima"])
def test_prevision_et_evaluation(client, nom):
    parametres = {"epoques": 5} if nom in ("rnn", "lstm", "gru") else {}
    p = client.post(f"/api/prevision/{nom}", json={"parametres": parametres, "horizon": 4})
    assert p.status_code == 200 and len(p.json["previsions"]) == 4
    assert (p.json["ic_inferieur"] is not None) == (nom in ("arima", "sarima"))
    e = client.post(f"/api/evaluation/{nom}", json={"parametres": parametres})
    assert set(e.json["metriques"]) == {"ME", "MAE", "MSE", "RMSE", "MAPE"}


def test_comparaison_et_stabilite(client):
    r = client.post("/api/comparaison", json={"modeles": ["naif", "sarima"]})
    assert r.json["resultats"][0]["modele"] == "sarima"
    r = client.post("/api/stabilite", json={"modele": "rnn", "graines": [1, 2], "parametres": {"epoques": 5}})
    assert r.status_code == 200 and len(r.json["essais"]) == 2


def test_gestion_du_registre(client):
    r = client.post("/api/modeles", json={"nom": "mm6", "base": "moyenne_mobile", "parametres": {"ordre": 6}})
    assert r.status_code == 201 and "mm6" in [m["nom"] for m in r.json["modeles"]]
    assert client.delete("/api/modeles/mm6").status_code == 200
    assert client.delete("/api/modeles/mm6").status_code == 400
    client.delete("/api/modeles/naif")
    r = client.post("/api/modeles/reinitialiser")
    assert "naif" in [m["nom"] for m in r.json["modeles"]]


@pytest.mark.parametrize("url, corps", [
    ("/api/prevision/inconnu", {}), ("/api/prevision/naif", {"horizon": 0}),
    ("/api/prevision/naif", {"jeu": "absent"}), ("/api/prevision/arima", {"parametres": {"p": "x"}}),
    ("/api/prevision/arima", {"parametres": [1]}), ("/api/comparaison", {"modeles": []}),
    ("/api/comparaison", {"critere": "R2"}), ("/api/evaluation/naif", {"taille_test": 59}),
    ("/api/stabilite", {"graines": [1]}), ("/api/modeles", {"nom": "x", "base": []}),
])
def test_erreurs_en_json(client, url, corps):
    r = client.post(url, json=corps)
    assert r.status_code == 400 and r.json["erreur"]


def test_autres_erreurs(client):
    assert client.post("/api/comparaison", data="x").status_code == 400
    assert client.post("/api/import", data={}).status_code == 400
    assert client.get("/api/rien").status_code == 404
    gros = {"fichier": (io.BytesIO(b"x" * (6 * 1024 * 1024)), "g.csv")}
    assert client.post("/api/import", data=gros).status_code == 413
