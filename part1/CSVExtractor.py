import pandas as pd
import torch
import re
import json

from collections import Counter
from torch.nn.utils.rnn import pad_sequence

class CSVExtractor:
    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.vocab = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        self.df = None


    def read_csv(self):
        self.df = pd.read_csv(self.csv_file)


    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", str(text).lower())


    def build_vocab(self):
        words = []

        for _, row in self.df.iterrows():
            words.extend(self.tokenize(row["name"]))
            words.extend(self.tokenize(row["info"]))

        for word in Counter(words):
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab)


    def encode_data(self):
        src_sequences = []
        tgt_sequences = []

        for _, row in self.df.iterrows():
            src = [
                self.vocab.get(word, 1)
                for word in self.tokenize(row["name"])
            ]

            tgt = [
                self.vocab.get(word, 1)
                for word in self.tokenize(row["info"])
            ]

            src_sequences.append(src + [3])
            tgt_sequences.append([2] + tgt + [3])

        return src_sequences, tgt_sequences


    def create_tensors(self, src_sequences, tgt_sequences):
        src_data = pad_sequence(
            [torch.tensor(x) for x in src_sequences],
            batch_first = True,
            padding_value = 0
        )

        tgt_data = pad_sequence(
            [torch.tensor(x) for x in tgt_sequences],
            batch_first = True,
            padding_value = 0
        )

        return src_data, tgt_data


    def save_data(self, src_data, tgt_data):
        torch.save({
            "src_data": src_data,
            "tgt_data": tgt_data,
            "vocab_size": len(self.vocab)
        }, "pokedex_data.pt")

        with open("vocabulary.json", "w") as file:
            json.dump(self.vocab, file)


    def extract(self):
        self.read_csv()
        self.build_vocab()

        src_sequences, tgt_sequences = self.encode_data()

        src_data, tgt_data = self.create_tensors(src_sequences, tgt_sequences)

        self.save_data(src_data, tgt_data)

        return src_data, tgt_data, len(self.vocab)