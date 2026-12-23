"""Réseau récurrent simple (cellule tanh)."""
from torch import nn

from models.neural import ModeleRecurrent


class ModeleRNN(ModeleRecurrent):
    nom = "rnn"
    libelle = "RNN"
    cellule = nn.RNN
