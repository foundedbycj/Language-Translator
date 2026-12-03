import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn


class SelfAttention(nn.Module):

    def __init__(self,dim_model):
        self.dim_model = dim_model
        super().__init__()

        self.wQ  = nn.Linear(dim_model,dim_model)
        self.wK  = nn.Linear(dim_model,dim_model)
        self.wV  = nn.Linear(dim_model,dim_model)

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

class MultiHeadAttn
    