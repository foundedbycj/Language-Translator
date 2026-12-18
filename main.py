import torch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from text_module import Tokeniser,PositionalEncoding
from torch.nn import Embedding
from sklearn.model_selection import train_test_split
from model import Encoder, Transformer
from torch.utils.data import DataLoader,TensorDataset

data = pd.read_csv('DATA/hindi_english_parallel.csv')
data = data[:1000]
#create both english and hindi vocab
eng_vocab = {"<PAD>":0,
         "<UNK>" : 1,
         "<SOS>" : 2,
         "<EOS>" : 3}

hindi_vocab = {"<PAD>":0,
         "<UNK>" : 1,
         "<SOS>" : 2,
         "<EOS>" : 3}



tokeniser = Tokeniser()


X = data['english']
y = data['hindi']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# Perform Tokenisation on train&test set


X_train = tokeniser.tokenise(X_train)
y_train  = tokeniser.tokenise(y_train)



# Update the vocab
for sentence in X_train:
    for word in sentence:
        if word not in eng_vocab:
            eng_vocab[word] = len(eng_vocab)

for sentence in y_train : 
    for word in sentence:
        if word not in hindi_vocab:
            hindi_vocab[word] = len(hindi_vocab)

# Update the train data indicies as per the vocab indicies
def encode_text(text, vocab):
    encoded = []

    for sentence in text:
        ids = []

        for word in sentence:
            ids.append(
                vocab.get(word, vocab["<UNK>"])
            )

        encoded.append(torch.tensor(ids,dtype=torch.long))

    return encoded

X_train = encode_text(X_train,vocab=eng_vocab)
y_train= encode_text(y_train,vocab=hindi_vocab)

X_train = nn.utils.rnn.pad_sequence(X_train,batch_first=True,padding_value=eng_vocab["<PAD>"])
y_train = nn.utils.rnn.pad_sequence(y_train,batch_first=True,padding_value=hindi_vocab["<PAD>"])

# INITIALISE THE DATASET 
dataset = TensorDataset(X_train,y_train)
loader  = DataLoader(dataset,32,False)

# INITIATE  THE MODEL CLASS
model = Transformer(len(eng_vocab),
len(hindi_vocab),
dim_model=256,
num_head=8,
d_ff=512,
num_layer=6,
src_pad_idx=eng_vocab["<PAD>"],
tgt_pad_idx=hindi_vocab["<PAD>"],
dropout=0.1)

criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(model.parameters(),lr=0.0001)

print(torch.cuda.is_available())

#TRAINING LOOP 

def train_model(epochs):
    model.train()

    for epoch in range(epochs):
        for batch in loader:
            X_batch,y_batch = batch

            y_pred = model(X_batch,y_batch[:,:-1])

            loss = criterion(y_pred.view(-1,len(hindi_vocab)),y_batch[:,1:].reshape(-1))

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        print(f"Epoch {epoch+1} Loss: {loss.item()}")


train_model(27)

torch.save(obj={
    'eng_vocab' : eng_vocab,
    'hindi_vocab ' : hindi_vocab,
    'weights' : model.state_dict()
},f='weights.pt')


