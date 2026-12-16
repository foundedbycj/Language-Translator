import torch 
import torch.nn as nn
from model import Transformer
import pandas as pd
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
data = data[1000:2000]
#create both english and hindi vocab

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load('weights.pt',map_location='cpu',weights_only=True)

eng_vocab  = checkpoint['eng_vocab']

hindi_vocab = checkpoint['hindi_vocab ']

weights     = checkpoint['weights']

tokeniser = Tokeniser()


X = data['english']
y = data['hindi']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=42)

# Perform Tokenisation on train&test set


X_test = tokeniser.tokenise(X_test)
y_test  = tokeniser.tokenise(y_test)



# Update the test data indicies as per the vocab indicies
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

X_test = encode_text(X_test,vocab=eng_vocab)
y_test= encode_text(y_test,vocab=hindi_vocab)

X_test = nn.utils.rnn.pad_sequence(X_test,batch_first=True,padding_value=eng_vocab["<PAD>"])
y_test = nn.utils.rnn.pad_sequence(y_test,batch_first=True,padding_value=hindi_vocab["<PAD>"])


dataset = TensorDataset(X_test,y_test)
loader  = DataLoader(dataset,32,False)



model = Transformer(len(eng_vocab),
len(hindi_vocab),
dim_model=256,
num_head=8,
d_ff=512,
num_layer=6,
src_pad_idx=eng_vocab["<PAD>"],
tgt_pad_idx=hindi_vocab["<PAD>"],
dropout=0.1)



id_to_hindi = {v:k for k,v in hindi_vocab.items()}
id_to_eng   = {v:k for k,v in eng_vocab.items()}


def decode(id,vocab):
    words = []
    for token in id:

        word =vocab.get(token,"UNK")

        if word == "<EOS>":
            break

        if word not in {"<PAD>","<SOS>"}:

            words.append(word)
    
    return " ".join(words)

all_actual = []
all_prediction  = []


model.load_state_dict(weights)

model.eval()

with torch.no_grad():

    for src,tgt in loader:
        
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)

        decoder_in = tgt[:,:-1]

        output = model(src,decoder_in)

        prediction = torch.argmax(output,dim=-1)

        all_prediction.extend(prediction.cpu().tolist())

        all_actual.extend(tgt[:,1:].cpu().tolist())


for i in range(min(1, len(all_prediction))):

    print("\n" + "=" * 60)

    print("SAMPLE:", i + 1)

    print("ENGLISH:")
    print(decode(X_test[i].tolist(), id_to_eng))

    print("\nPREDICTED HINDI:")
    print(decode(all_prediction[i], id_to_hindi))

    print("\nACTUAL HINDI:")
    print(decode(all_actual[i], id_to_hindi))

    print("=" * 60)






