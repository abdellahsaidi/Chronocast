"""Application Flask Chronocast : API REST JSON et tableau de bord."""
import uuid
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import config
from models import registry
from models.base import entier
from services import forecasting
from services.preprocessing import (
    FREQUENCES, ErreurDonnees, NormalisationMinMax, charger_serie, creer_fenetres,
    frequence_de, periode_saisonniere, separer,
)

EXEMPLE = "exemple"


def decrire(identifiant, nom, serie):
    frequence = frequence_de(serie)
    return {
        "id": identifiant,
        "nom": nom,
        "dates": [d.strftime("%Y-%m-%d") for d in serie.index],
        "valeurs": forecasting.valeurs_json(serie),
        "observations": len(serie),
        "manquantes": int(serie.isna().sum()),
        "frequence": FREQUENCES[frequence][0],
        "periode": periode_saisonniere(serie),
    }


def creer_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.TAILLE_MAX_FICHIER
    app.json.sort_keys = False

    # Jeux de données gardés en mémoire (application locale, sans base de données).
    jeux = OrderedDict({EXEMPLE: (config.FICHIER_EXEMPLE.name, charger_serie(config.FICHIER_EXEMPLE))})

    def corps():
        donnees = request.get_json(silent=True)
        if not isinstance(donnees, dict):
            raise ErreurDonnees("Le corps de la requête doit être un objet JSON.")
        return donnees

    def jeu(donnees):
        identifiant = donnees.get("jeu", EXEMPLE)
        if not isinstance(identifiant, str) or identifiant not in jeux:
            raise ErreurDonnees("Jeu de données inconnu : importez à nouveau le fichier.")
        return jeux[identifiant][1]

    @app.errorhandler(ErreurDonnees)
    def erreur_donnees(exc):
        return jsonify(erreur=str(exc)), 400

    @app.errorhandler(HTTPException)
    def erreur_http(exc):
        messages = {404: "Ressource introuvable.", 405: "Méthode non autorisée.",
                    413: "Fichier trop volumineux (5 Mo maximum)."}
        return jsonify(erreur=messages.get(exc.code, exc.description)), exc.code

    @app.errorhandler(Exception)
    def erreur_interne(exc):
        app.logger.exception("Erreur interne")
        return jsonify(erreur="Erreur interne du serveur (voir le terminal)."), 500

    @app.get("/")
    def accueil():
        return render_template("index.html")

    @app.get("/api/donnees")
    def donnees_courantes():
        identifiant = request.args.get("jeu", EXEMPLE)
        serie = jeu({"jeu": identifiant})
        return jsonify(decrire(identifiant, jeux[identifiant][0], serie))

    @app.post("/api/import")
    def importer():
        fichier = request.files.get("fichier")
        if fichier is None or not fichier.filename:
            raise ErreurDonnees("Aucun fichier reçu (champ « fichier »).")
        serie = charger_serie(fichier.read(), fichier.filename)
        identifiant = uuid.uuid4().hex
        jeux[identifiant] = (fichier.filename, serie)
        while len(jeux) > config.MAX_JEUX_EN_MEMOIRE:
            del jeux[next(k for k in jeux if k != EXEMPLE)]
        return jsonify(decrire(identifiant, fichier.filename, serie)), 201

    @app.post("/api/pretraitement")
    def pretraiter():
        d = corps()
        fenetre = entier("fenetre", d.get("fenetre", 12), 1, 104)
        train, test = separer(jeu(d), entier("taille_test", d.get("taille_test", config.TAILLE_TEST), 1, 120))
        normalisation = NormalisationMinMax().ajuster(train)
        X, y = creer_fenetres(normalisation.transformer(train), fenetre)
        return jsonify(
            apprentissage={"taille": len(train), "debut": str(train.index[0].date()), "fin": str(train.index[-1].date())},
            test={"taille": len(test), "debut": str(test.index[0].date()), "fin": str(test.index[-1].date())},
            normalisation={"min": normalisation.minimum, "max": normalisation.maximum},
            train_normalise=normalisation.transformer(train).tolist(),
            fenetres={"nombre": len(X), "taille": fenetre, "premiere_entree": X[0].tolist(), "premiere_cible": float(y[0])},
        )

    @app.get("/api/modeles")
    def modeles():
        return jsonify(modeles=registry.lister(), bases=list(registry.CLASSES_DE_BASE))

    @app.post("/api/modeles")
    def ajouter_modele():
        d = corps()
        base = d.get("base")
        if not isinstance(base, str) or base not in registry.CLASSES_DE_BASE:
            raise ErreurDonnees("Type de modèle de base inconnu.")
        registry.enregistrer(d.get("nom"), registry.CLASSES_DE_BASE[base], d.get("parametres"),
                             d.get("libelle") or d.get("nom"))
        return jsonify(modeles=registry.lister()), 201

    @app.delete("/api/modeles/<nom>")
    def supprimer_modele(nom):
        registry.supprimer(nom)
        return jsonify(modeles=registry.lister())

    @app.post("/api/modeles/reinitialiser")
    def reinitialiser_modeles():
        registry.reinitialiser()
        return jsonify(modeles=registry.lister())

    # Une route par modèle : /api/prevision/rnn, /lstm, /gru, /arima, /sarima, ...
    @app.post("/api/prevision/<nom>")
    def prevision(nom):
        d = corps()
        return jsonify(forecasting.prevoir(jeu(d), nom, d.get("parametres"), d.get("horizon", config.HORIZON)))

    @app.post("/api/evaluation/<nom>")
    def evaluation(nom):
        d = corps()
        return jsonify(forecasting.evaluer(jeu(d), nom, d.get("parametres"),
                                           d.get("taille_test", config.TAILLE_TEST)))

    @app.post("/api/comparaison")
    def comparaison():
        d = corps()
        return jsonify(forecasting.comparer(
            jeu(d), d.get("modeles"), d.get("parametres"),
            d.get("taille_test", config.TAILLE_TEST), d.get("critere", "RMSE")))

    @app.post("/api/stabilite")
    def stabilite():
        d = corps()
        return jsonify(forecasting.stabilite(
            jeu(d), d.get("modele", "lstm"), d.get("graines", [1, 2, 3, 4, 5]),
            d.get("parametres"), d.get("taille_test", config.TAILLE_TEST)))

    return app


app = creer_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
