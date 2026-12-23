"""Long Short-Term Memory."""
from torch import nn

from models.neural import ModeleRecurrent


class ModeleLSTM(ModeleRecurrent):
    nom = "lstm"
    libelle = "LSTM"
    cellule = nn.LSTM
