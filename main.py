import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser
data = pd.read_csv('demo.csv')
X =  data['Comment']

tokeniser = Tokeniser()
print(tokeniser.tokenise(X))

