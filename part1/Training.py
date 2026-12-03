import torch
from torch import nn as nn
from torch import optim as optim
import torch.utils.data as data
from EncoderLayer import EncoderLayer
from DecoderLayer import DecoderLayer
from PositionalEncoding import PositionalEncoding
from Transformer import Transformer
import math
import copy

class Training():
    def __init__(self, src_data, tgt_data, vocab_size):
        self.src_data = src_data
        self.tgt_data = tgt_data

        self.src_vocab_size = vocab_size
        self.tgt_vocab_size = vocab_size

        self.transformer = Transformer()


    def trainer(self):
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = optim.Adam(self.transformer.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

        self.transformer.train()

        for epoch in range(100):
            optimizer.zero_grad()
            output = self.transformer(self.src_data, self.tgt_data[:, :-1])
            loss = self.criterion(output.contiguous().view(-1, self.tgt_vocab_size), self.tgt_data[:, 1:].contiguous().view(-1))
            loss.backward()
            optimizer.step()
            print(f"Epoch: {epoch+1}, Loss: {loss.item()}")


    def evaluator(self):
        self.transformer.eval()
        max_seq_length = self.src_data.size(1)

        val_src_data = torch.randint(1, self.src_vocab_size, (64, max_seq_length)) 
        val_tgt_data = torch.randint(1, self.tgt_vocab_size, (64, max_seq_length)) 

        with torch.no_grad():
            val_output = self.transformer(val_src_data, val_tgt_data[:, :-1])
            val_loss = self.criterion(val_output.contiguous().view(-1, self.tgt_vocab_size), val_tgt_data[:, 1:].contiguous().view(-1))
            print(f"Validation Loss: {val_loss.item()}")