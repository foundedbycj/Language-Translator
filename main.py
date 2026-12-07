import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser,PositionalEncoding
from torch.nn import Embedding
from sklearn.model_selection import train_test_split
data = pd.read_csv('DATA/hindi_english_parallel.csv')
vocab = {"PAD":0,
         "UNK":1}


X = data[['english']]
y = data['hindi']

X_train,x_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)


print(y_test)
