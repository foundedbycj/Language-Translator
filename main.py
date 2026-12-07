import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser,PositionalEncoding
from torch.nn import Embedding
from sklearn.model_selection import train_test_split
from model import Encoder


data = pd.read_csv('DATA/hindi_english_parallel.csv')
data = data.dropna(axis=0)
#create a vocab
vocab = {"PAD":0,
         "UNK":1}

tokeniser = Tokeniser()


X = data['english']
y = data['hindi']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# Perform Tokenisation on train&test set

X_tokenised_train = tokeniser.tokenise(X_train)
X_tokenised_test  = tokeniser.tokenise(X_test)



# Update the vocab
for sentence in X_tokenised_train:
    for word in sentence:
        if word not in vocab:
            vocab[word] = len(vocab)



print(vocab)