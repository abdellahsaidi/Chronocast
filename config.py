"""Configuration centrale de Chronocast."""
from pathlib import Path

DOSSIER_PROJET = Path(__file__).resolve().parent
FICHIER_EXEMPLE = DOSSIER_PROJET / "data" / "ventes_mensuelles.csv"

GRAINE = 42
TAILLE_TEST = 12
HORIZON = 12
NIVEAU_CONFIANCE = 0.95

TAILLE_MAX_FICHIER = 5 * 1024 * 1024   # 5 Mo
MAX_OBSERVATIONS = 5000
MAX_JEUX_EN_MEMOIRE = 20
MAX_HORIZON = 120
MAX_GRAINES = 10
