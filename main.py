import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser,PositionalEncoding
from torch.nn import Embedding
data = pd.read_csv('demo.csv')
X =  data['Comment']

tokeniser = Tokeniser()
tokenised = tokeniser(X)

embedding_model = Embedding(num_embeddings=10000,embedding_dim=X[-2])
positional_encoder =  PositionalEncoding()
