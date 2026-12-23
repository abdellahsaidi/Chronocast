"""Base commune des réseaux récurrents (RNN, LSTM, GRU) en PyTorch, sur CPU.

Équations (implémentées par les couches PyTorch correspondantes) :
  RNN  : h_t = tanh(W_x x_t + W_h h_{t-1} + b)
  LSTM : portes f, i, o ; c_t = f*c_{t-1} + i*tanh(...) ; h_t = o*tanh(c_t)
  GRU  : portes z, r ; h_t mélange h_{t-1} et un état candidat
La sortie est y_hat = W_y h_L + b_y.
"""
import random

import numpy as np
import torch
from torch import nn

import config
from models.base import ModelePrevision
from services.preprocessing import ErreurDonnees, NormalisationMinMax, creer_fenetres


def fixer_graine(graine):
    """Rend l'apprentissage reproductible (même machine, mêmes versions)."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


class _Reseau(nn.Module):
    def __init__(self, cellule, neurones, couches):
        super().__init__()
        self.recurrent = cellule(input_size=1, hidden_size=neurones, num_layers=couches, batch_first=True)
        self.sortie = nn.Linear(neurones, 1)

    def forward(self, x):
        etats, _ = self.recurrent(x)
        return self.sortie(etats[:, -1, :])


class ModeleRecurrent(ModelePrevision):
    famille = "Réseau de neurones"
    cellule = None
    parametres = {
        "fenetre": (12, "entier", 1, 104),
        "neurones": (32, "entier", 1, 256),
        "couches": (1, "entier", 1, 3),
        "epoques": (200, "entier", 1, 2000),
        "taux": (0.01, "reel", 0.00001, 1.0),
        "lot": (16, "entier", 1, 512),
        "differences": (1, "entier", 0, 1),
        "graine": (config.GRAINE, "entier", 0, 2**31 - 1),
    }

    def _entrainer(self, valeurs):
        fixer_graine(self.p["graine"])
        # Par défaut on apprend les variations y_t - y_{t-1} (série avec tendance) ;
        # differences = 0 applique le réseau directement aux valeurs.
        cible = np.diff(valeurs) if self.p["differences"] else valeurs
        fenetre = self.p["fenetre"]
        if len(cible) < fenetre + 2:
            raise ErreurDonnees(
                f"Données insuffisantes pour une fenêtre de {fenetre} : réduisez « fenetre »."
            )
        # min et max sont calculés sur l'apprentissage uniquement.
        self.normalisation = NormalisationMinMax().ajuster(cible)
        normalisees = self.normalisation.transformer(cible)
        X, y = creer_fenetres(normalisees, fenetre)
        X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

        self.reseau = _Reseau(type(self).cellule, self.p["neurones"], self.p["couches"])
        optimiseur = torch.optim.Adam(self.reseau.parameters(), lr=self.p["taux"])
        critere = nn.MSELoss()
        generateur = torch.Generator().manual_seed(self.p["graine"])
        self.pertes = []
        self.reseau.train()
        for _ in range(self.p["epoques"]):
            ordre = torch.randperm(len(X), generator=generateur)
            total = 0.0
            for debut in range(0, len(X), self.p["lot"]):
                indices = ordre[debut:debut + self.p["lot"]]
                optimiseur.zero_grad()
                perte = critere(self.reseau(X[indices]), y[indices])
                perte.backward()
                nn.utils.clip_grad_norm_(self.reseau.parameters(), 1.0)
                optimiseur.step()
                total += perte.item() * len(indices)
            self.pertes.append(total / len(X))
        if not np.isfinite(self.pertes[-1]):
            raise ErreurDonnees("L'apprentissage a divergé : réduisez le taux d'apprentissage.")
        self.derniere_fenetre = normalisees[-fenetre:]
        self.derniere_valeur = float(valeurs[-1])

    def _predire(self, horizon):
        """Prévision récursive : chaque prévision est réinjectée dans la fenêtre."""
        self.reseau.eval()
        fenetre = list(self.derniere_fenetre)
        sorties = []
        with torch.no_grad():
            for _ in range(horizon):
                x = torch.tensor(fenetre, dtype=torch.float32).reshape(1, -1, 1)
                suivante = float(self.reseau(x).item())
                sorties.append(suivante)
                fenetre = fenetre[1:] + [suivante]
        previsions = self.normalisation.inverser(sorties)
        if self.p["differences"]:
            previsions = self.derniere_valeur + np.cumsum(previsions)
        return previsions, None
