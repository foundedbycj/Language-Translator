import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser,PositionalEncoding
from torch.nn import Embedding
from sklearn.model_selection import train_test_split
from model import Encoder
from torch.utils.data import dataloader

data = pd.read_csv('DATA/hindi_english_parallel.csv')
data = data.dropna(axis=0)
#create a vocab
vocab = {"<PAD>":0,
         "<UNK>":1}


tokeniser = Tokeniser()


X = data['english']
y = data['hindi']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# Perform Tokenisation on train&test set

X_train = tokeniser.tokenise(X_train)
X_train  = tokeniser.tokenise(X_test)



# Update the vocab
for sentence in X_train:
    for word in sentence:
        if word not in vocab:
            vocab[word] = len(vocab)


# Update the train data indicies as per the vocab indicies
def encode_text(text, vocab):
    encoded = []

    for sentence in text:
        ids = []

        for word in sentence:
            ids.append(
                vocab.get(word, vocab["<UNK>"])
            )

        encoded.append(torch.tensor(id,dtype=torch.long))

    return encoded

X_train = encode_text(X_train,vocab=vocab)
X_train = encode_text(X_test,vocab=vocab)

X_train = nn.utils.rnn.pad_sequence(X_train,batch_first=True,padding_value=vocab["<PAD>"])
X_test = nn.utils.rnn.pad_sequence(X_test,batch_first=True,padding_value=vocab["<PAD>"])

# Initiate the embeddings

embedding_model = Embedding(num_embeddings=len(vocab),embedding_dim=256)

X_train_embedding = embedding_model(X_train)
X_test_embedding  = embedding_model(X_test)


# Initiate the Positional encoding
positional_encoding = PositionalEncoding(dim_model=1024,max_len=5000)

X_train_encoding  = positional_encoding(X_train_embedding)
X_test_encoding  = positional_encoding(X_test_embedding)

X_train  = X_train_embedding + X_train_encoding
X_test   = X_test_embedding  + X_test_encoding

print(X_test)

