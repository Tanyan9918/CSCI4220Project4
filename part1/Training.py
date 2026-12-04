import torch
from torch import nn as nn
from torch import optim as optim
from Transformer import Transformer

class Training():
    def __init__(self, src_data, tgt_data, vocab_size):
        self.src_data = src_data
        self.tgt_data = tgt_data

        self.src_vocab_size = vocab_size
        self.tgt_vocab_size = vocab_size

        self.d_model = 128
        self.num_heads = 4
        self.num_layers = 2
        self.d_ff = 512
        self.max_seq_length = max(src_data.size(1), tgt_data.size(1))
        self.dropout = 0.1

        self.transformer = Transformer(
            self.src_vocab_size,
            self.tgt_vocab_size,
            self.d_model,
            self.num_heads,
            self.num_layers,
            self.d_ff,
            self.max_seq_length,
            self.dropout
        )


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

        torch.save({
            "model_state_dict": self.transformer.state_dict(),
            "src_vocab_size": self.src_vocab_size,
            "tgt_vocab_size": self.tgt_vocab_size,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "max_seq_length": self.max_seq_length,
            "dropout": self.dropout
        }, "transformer.pth")


    def evaluator(self):
        self.transformer.eval()
        max_seq_length = self.src_data.size(1)

        val_src_data = torch.randint(1, self.src_vocab_size, (64, max_seq_length)) 
        val_tgt_data = torch.randint(1, self.tgt_vocab_size, (64, max_seq_length)) 

        with torch.no_grad():
            val_output = self.transformer(val_src_data, val_tgt_data[:, :-1])
            val_loss = self.criterion(val_output.contiguous().view(-1, self.tgt_vocab_size), val_tgt_data[:, 1:].contiguous().view(-1))
            print(f"Validation Loss: {val_loss.item()}")