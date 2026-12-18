import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn

#Building a tokeniser  to split and tokenise the text

class Tokeniser:


    def tokenise(self,data):

        """ This Function will convert text to lowercase 
        and split the text """

        text = []
        for sentence in data:

            token = sentence.lower().split()


            text.append(token)

        return text


# PERFORM POSTIONAL ENCODING
class PositionalEncoding(nn.Module):

    def __init__(self,dim_model,max_len = 5000,dropout = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len,dim_model)
        position = torch.arange(0,max_len).unsqueeze(1)
        k = torch.arange(0,dim_model,2)/dim_model

        div_term = 1/(10000**k)
        

        pe[:,0::2]  = torch.sin(position *  div_term)
        pe[:,1::2]  = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe',pe)

    def forward(self,x):
        x = x + self.pe[:,:x.size(1),:]
        return self.dropout(x)
        



    

    