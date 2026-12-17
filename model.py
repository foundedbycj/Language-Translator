from text_module import PositionalEncoding
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
import math


# SELF ATTENTION
class SelfAttention(nn.Module):

    def __init__(self,dim_model,head_dim,dropout=0.1):
        super().__init__()
        self.head_dim = head_dim
        self.wQ  = nn.Linear(dim_model,head_dim)
        self.wK  = nn.Linear(dim_model,head_dim)
        self.wV  = nn.Linear(dim_model,head_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,valid_mask=None,casual_mask=None,key_value=None):

        q =  self.wQ(x)
        k =  self.wK (key_value)
        v =  self.wV(key_value)


        scores = q @ torch.transpose(k,dim0=1,dim1=2)
        scores = scores/math.sqrt(k.shape[-1])
        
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



# MULTIHEAD ATTENTION (DERIVED FROM SELF ATTENTION)
class MultiHeadAttention (nn.Module):
    def __init__(self,dim_model,num_head,dropout):
        super().__init__()
        
        self.num_head = num_head

        self.head_dim = dim_model//num_head
        self.heads = nn.ModuleList([
            SelfAttention(dim_model,self.head_dim,dropout)
            for _ in range (num_head)
            ])
        self.wO  = nn.Linear(dim_model,dim_model)


    def forward(self,x,valid_mask=None,casual_mask=None,key_value=None):


        if key_value is None:
            key_value=x


        output = []
        for head in self.heads:
            score = head(x,valid_mask,casual_mask,key_value)
            output.append(score)


        output=torch.cat(output,dim=-1)
        return self.wO(output)


#  Linear PASS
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


# ONE BLOCK OF ENCODER
class EncoderLayer(nn.Module):

    def __init__(self,dim_model,num_head,dff,dropout):
        super().__init__()

        self.attention = MultiHeadAttention(dim_model,num_head,dropout)
        self.layernorm1 = nn.LayerNorm(dim_model)
        self.layernorm2 = nn.LayerNorm(dim_model)


        self.fc1  = FeedForward(dim_model,dff,dropout)

    def forward(self,x,valid_mask=None):

        attn_output = self.attention(x,valid_mask=valid_mask)
        norm1  = self.layernorm1(attn_output+x)
        output  = self.fc1(norm1)
        norm2 = self.layernorm2(output+norm1)

        if valid_mask is not None:
            x = x*valid_mask.unsqueeze(-1).float()

        return x 
            

# STACK OF ENCODER BLOCKS TOGETHER( n = 6)
class Encoder(nn.Module):
    
    def __init__(self,dim_model,num_head,d_ff,dropout,num_layer):
        super().__init__()

        self.layers = nn.ModuleList([
            EncoderLayer(dim_model,num_head,d_ff,dropout)
            for _ in range(num_layer)])


    def forward(self,x,valid_mask):
        for layer in self.layers:
            x = layer(x,valid_mask)

        return x



# DECODER BLOCK (FOR HINDI TRANSLATION)
class DecoderLayer(nn.Module):

    def __init__(self,num_head,dim_model,d_ff,dropout):
        super().__init__()

        self.masked_attn = MultiHeadAttention(dim_model,num_head,dropout)
        self.cross_attn  = MultiHeadAttention(dim_model,num_head,dropout)
        self.ff    = FeedForward(dim_model,d_ff,dropout)
        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.norm3 = nn.LayerNorm(dim_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,encoder_ouput,tgt_valid_mask,src_valid_mask):

        seq_len = x.size(1)
        casual_mask = torch.triu(torch.ones(seq_len,seq_len,device=x.device),diagonal=1).bool()
        attn = self.masked_attn(x,valid_mask=tgt_valid_mask,casual_mask=casual_mask)
        x = self.norm1(x + self.dropout(attn))

        attn = self.cross_attn(x,key_value=encoder_ouput,valid_mask=src_valid_mask)

        x = self.norm2(x+self.dropout(attn))

        output = self.ff(x)

        x = self.norm3(x+self.dropout(output))

        return(x)



# STACKS OF DECODERS (n=6)
class Decoder(nn.Module):
    def __init__(self,dim_model,num_head,d_ff,dropout,num_layer):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(dim_model=dim_model,
            d_ff=d_ff,
            num_head=num_head,
            dropout=dropout)

            for _ in range(num_layer)
        ])

    def forward(self,x,encoder_output,tgt_valid_mask,src_valid_mask):
        for layer in self.layers :
            x = layer(x,encoder_output,tgt_valid_mask,src_valid_mask)

        return x


# TRANSFORMER BLOCK (ENCODER + DECODER)
class Transformer(nn.Module):
    def __init__(self,
        src_vocab_size,
        tgt_vocab_size,
        dim_model,
        num_head,
        d_ff,
        num_layer,
        src_pad_idx,
        tgt_pad_idx,
        dropout=0.1):
        
        super().__init__()

        self.src_pad_idx=src_pad_idx
        self.tgt_pad_idx=tgt_pad_idx

        self.src_embedding=nn.Embedding(src_vocab_size,dim_model,padding_idx=src_pad_idx)
        self.tgt_embedding=nn.Embedding(tgt_vocab_size,dim_model,padding_idx=tgt_pad_idx)
        

        self.src_pe=PositionalEncoding(dim_model,5000,dropout)
        self.tgt_pe=PositionalEncoding(dim_model,5000,dropout)

        self.encoder=Encoder(dim_model,num_head,d_ff,dropout,num_layer)
        self.decoder=Decoder(dim_model,num_head,d_ff,dropout,num_layer)

        self.output_layer=nn.Linear(dim_model,tgt_vocab_size)

    
    def forward(self,src,tgt):

        src_valid_mask = src!=self.src_pad_idx
        tgt_valid_mask = tgt!=self.tgt_pad_idx


        src = self.src_embedding(src)
        src = self.src_pe(src)


        encoder_output = self.encoder(x=src,valid_mask=src_valid_mask)

        tgt = self.tgt_embedding(tgt)
        tgt = self.tgt_pe(tgt)

        decoder_output = self.decoder(tgt,encoder_output,tgt_valid_mask,src_valid_mask)

        output = self.output_layer(decoder_output)

        return output