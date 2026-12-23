"""Gated Recurrent Unit."""
from torch import nn

from models.neural import ModeleRecurrent


class ModeleGRU(ModeleRecurrent):
    nom = "gru"
    libelle = "GRU"
    cellule = nn.GRU
