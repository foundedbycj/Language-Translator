import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn


class SelfAttention(nn.Module):

    def __init__(self,dim_model,num_head,dropout=0.1):
        super().__init__()
        self.dim_model = dim_model
        self.num_head = num_head
        self.head_dim = dim_model//num_head

        self.wQ  = nn.Linear(dim_model,dim_model)
        self.wK  = nn.Linear(dim_model,dim_model)
        self.wV  = nn.Linear(dim_model,dim_model)

        self.wO  = nn.Linear(dim_model,dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,valid_mask=None,casual_mask=None):

        q =  self.wQ(x)
        k =  self.wK (x)
        v =  self.wV(x)


        scores = q @ torch.transpose(k,dim0=1,dim1=2)
        scores = scores/torch.sqrt((k.shape[-1]))
        
        if valid_mask is not None:
            scores  = scores.masked_fill(
                ~valid_mask.unsqueeze(1),
                float('-inf')
            )

        if casual_mask is not None:
            scores=scores.masked_fill(
                casual_mask,
                float('-inf')
            )

        output = torch.softmax(scores,dim=-1) @ v

        return output


    
class MultiHeadAttention (nn.Module):
    def __init__(self,dim_model,num_head,dropout):
        super().__init__()
        self.num_head = num_head
        self.head_dim = dim_model//num_head
        self.heads = nn.ModuleList([
            SelfAttention(dim_model,self.head_dim,dropout)
            for _ in range (num_head)
            ])
        self.wO = nn.Linear(dim_model,dim_model)

    def forward(self,x,valid_mask=None,casual_mask=None):


        output = []
        for head in self.heads:
            score = head(x,valid_mask,casual_mask)
            output.append(score)


        output=torch.cat(output,dim=-1)
        return self.wO(output)

class FeedForward(nn.Module):

    def __init__(self, dim_model, d_ff, dropout=0.1):
        super().__init__()

        self.fc1 = nn.Linear(dim_model, d_ff)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_ff, dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class EncoderLayer(nn.Module):

    def __init__(self,dim_model,dff,dropout):
        super().__init__()

        self.attention = MultiHeadAttention(dim_model,dropout)
        self.layernorm1 = nn.LayerNorm(dim_model)
        self.layernorm2 = nn.LayerNorm(dim_model)


        self.fc1  = FeedForward(dim_model,dff,dropout)

    def forward(self,x):

        attn_output = self.attention(x)
        norm1  = self.layernorm1(attn_output+x)
        output  = self.fc1(norm1)
        norm2 = self.layernorm2(output+norm1)
        return norm2

        
class Encoder(nn.Module):
    
    def __init__(self,dim_model,num_head,d_ff,dropout,num_layer):
        super().__init__()

        self.layer = nn.ModuleList([
            Encoder(dim_model,num_head,dropout)
            for _ in (num_layer)])


    def forward(self,x,valid_mask):
        for layer in self.layer:
            x = layer(x,valid_mask)
        mask = valid_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x*mask).sum(dim=1)
        pooled = pooled / mask.sum(dim=1).clamp(min=1)
        prediction = self.classifier(pooled)

        return(prediction)

    
class DecoderLayer(nn.Module):

    def __init__(self,dim_model,dropout):
        super().__init__()

        self.mask

class Decoder(nn.Module):
    

class Transformer(nn.Module):
    pass






    



    