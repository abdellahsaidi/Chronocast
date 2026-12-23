# Chronocast : prévision de séries temporelles

## Objectif
Application web qui importe une série temporelle, prévoit ses valeurs futures avec des réseaux récurrents (RNN, LSTM, GRU), des modèles statistiques (ARIMA, SARIMA) et des méthodes classiques, puis les compare.

## Technologies
Python, Flask, Pandas, NumPy, PyTorch (CPU), Statsmodels, Scikit-learn, HTML, CSS, JavaScript, Chart.js (fourni dans `static/vendor`, aucune connexion nécessaire à l'exécution).

## Architecture
```
chronocast/
├── app.py                 API Flask
├── config.py              constantes et limites
├── models/
│   ├── base.py            interface ModelePrevision
│   ├── neural.py          apprentissage commun des réseaux
│   ├── rnn.py, lstm.py, gru.py
│   ├── arima.py, sarima.py
│   ├── classiques.py      méthodes de référence
│   └── registry.py        registre MODELES
├── services/
│   ├── preprocessing.py   lecture, validation, Min-Max, fenêtres, découpage
│   ├── forecasting.py     prévision, comparaison, stabilité
│   └── evaluation.py      ME, MAE, MSE, RMSE, MAPE et classement
├── templates/index.html
├── static/                styles.css, app.js, vendor/
├── tests/
└── data/ventes_mensuelles.csv
```

## Installation sous Windows
Prérequis : Python **3.10 à 3.13, 64 bits** ([python.org](https://www.python.org/downloads/windows/), cocher « Add Python to PATH »). Aucun GPU ni CUDA. Internet est nécessaire pour installer les dépendances (PyTorch est volumineux).

Ouvrir une invite de commandes (`cmd`) dans le dossier `chronocast` :
```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Avec PowerShell, activer avec `.venv\Scripts\Activate.ps1`. Si les scripts sont bloqués : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Exécution
```bat
python app.py
```
Ouvrir <http://127.0.0.1:5000>. Raccourci : double-cliquer sur `lancer_windows.bat`.

L'application est prévue pour un usage local : les jeux importés et les modèles enregistrés restent en mémoire et disparaissent à l'arrêt.

## Format des données
Fichier `.csv` ou `.xlsx` (5 Mo, 5000 lignes au plus) avec les colonnes `date` et `valeur` :
```
date,valeur
2020-01-01,110.6
2020-02-01,112.9
```
- Dates `AAAA-MM-JJ` ou `JJ/MM/AAAA` ; séparateur `,`, `;` ou tabulation ; virgule décimale acceptée avec `;`.
- Fréquence quotidienne, hebdomadaire, mensuelle, trimestrielle ou annuelle.
- Valeurs vides et périodes absentes : interpolation linéaire (30 % de manquants au plus). Le découpage est fait **avant** l'interpolation ; les valeurs de test manquantes sont ignorées dans les métriques.

`data/ventes_mensuelles.csv` : 60 observations mensuelles (janvier 2020 à décembre 2024), avec tendance et saisonnalité.

## Méthode
- **Découpage chronologique** : les N dernières observations forment le test (12 par défaut). Elles ne servent ni à l'apprentissage, ni à la normalisation, ni à l'estimation des paramètres.
- **Min-Max** : `x' = (x − min) / (max − min)`, inverse `x = x'(max − min) + min`, min et max appris sur l'apprentissage.
- **Fenêtres glissantes** : L valeurs consécutives prédisent la suivante. La prévision à plusieurs pas est **récursive**.
- **Différenciation** : par défaut (`differences = 1`), les réseaux apprennent les variations `y_t − y_{t−1}` avant la normalisation, puis les prévisions sont cumulées. Un réseau appliqué aux valeurs brutes extrapole mal une tendance. Mettre `differences = 0` pour le pipeline sans différenciation.
- **Reproductibilité** : graine fixée pour Python, NumPy et PyTorch, algorithmes déterministes, un seul thread. Les résultats sont identiques sur une même machine avec les mêmes versions ; ils peuvent légèrement différer d'une machine à l'autre.
- **ARIMA / SARIMA** : `SARIMAX` de Statsmodels, intervalles de confiance à 95 %. Les réseaux n'en fournissent pas.
- **Métriques** (erreur `e = réel − prévu`) : ME, MAE, MSE, RMSE, MAPE (en %, valeurs réelles nulles exclues). Classement par RMSE par défaut ; pour ME, par valeur absolue.
- **Stabilité** : même réseau entraîné avec 2 à 10 graines ; moyenne, écart-type et coefficient de variation.

Le classement porte sur un seul découpage de test : il ne garantit pas les performances futures.

## Résultats sur le jeu d'exemple
Test = 2024, paramètres par défaut, machine de développement (Linux, CPU) :

| Modèle | RMSE | MAPE (%) |
|---|---|---|
| Holt-Winters additif | 4,82 | 1,73 |
| Régression tendance + saison | 4,82 | 1,73 |
| SARIMA | 4,90 | 1,62 |
| LSTM | 7,94 | 3,24 |
| RNN | 8,25 | 3,26 |
| GRU | 9,27 | 3,78 |
| Naïf saisonnier | 20,77 | 9,82 |
| ARIMA | 34,49 | 14,53 |

ARIMA(1,1,1) n'a pas de composante saisonnière, d'où son erreur élevée. Les réseaux sont sensibles à la graine avec si peu de données (voir l'onglet Stabilité). Holt-Winters coïncide avec la régression parce que ses coefficients de lissage estimés sont pratiquement nuls.

## API (JSON)
| Méthode et URL | Rôle | Corps |
|---|---|---|
| `GET /api/donnees?jeu=exemple` | lire un jeu | – |
| `POST /api/import` | importer un fichier | formulaire, champ `fichier` |
| `POST /api/pretraitement` | découpage, Min-Max, fenêtres | `jeu`, `taille_test`, `fenetre` |
| `POST /api/prevision/<nom>` | prévoir (`rnn`, `lstm`, `gru`, `arima`, `sarima`, …) | `jeu`, `horizon`, `parametres` |
| `POST /api/evaluation/<nom>` | évaluer un modèle | `jeu`, `taille_test`, `parametres` |
| `POST /api/comparaison` | comparer et classer | `jeu`, `modeles`, `parametres` (par nom), `taille_test`, `critere` |
| `POST /api/stabilite` | test des graines | `jeu`, `modele`, `graines`, `parametres`, `taille_test` |
| `GET /api/modeles` | lister le registre | – |
| `POST /api/modeles` | enregistrer un modèle | `nom`, `base`, `parametres` |
| `DELETE /api/modeles/<nom>` | supprimer | – |
| `POST /api/modeles/reinitialiser` | restaurer le registre | – |

Tous les champs `jeu` valent `exemple` par défaut. Les erreurs sont renvoyées sous la forme `{"erreur": "..."}` avec le code 400, 404, 405, 413 ou 500.

Exemple :
```bat
curl -X POST http://127.0.0.1:5000/api/prevision/sarima -H "Content-Type: application/json" -d "{\"horizon\": 6}"
```

## Ajouter un modèle
Hériter de `ModelePrevision`, définir `nom`, `libelle`, `parametres`, `_entrainer(valeurs)` et `_predire(horizon)`, puis appeler `enregistrer("nom", MaClasse)` de `models/registry.py`.

## Tests
```bat
.venv\Scripts\activate
python -m pytest -v
```
