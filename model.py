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

    def forward(self,x,valid_mask):

        q =  self.wQ(x)
        k =  self.wK (x)
        v =  self.wV(x)


        scores = q @ torch.transpose(k,dim0=1,dim1=2)
        scores = scores/torch.sqrt(torch.tensor(k.shape[-1]))
        
        if valid_mask is not None:
            scores  = scores.masked_fill(
                ~valid_mask.unsqueeze(1),
                float('-inf')
            )


        

        output = torch.softmax(scores) @ v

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

    def forward(self,x):


        output = []
        for head in self.heads:
            score = head(x)
            output.append(score)


        output=torch.cat(output,dim=-1)
        return self.wO(output)







    



    