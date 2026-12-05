import torch
import json
import re

from Transformer import Transformer

class GenerateChat:
    def __init__(self, model_path, vocab_path):
        self.model_path = model_path
        self.vocab_path = vocab_path

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu" 
        )

        self.load_vocab()
        self.load_model()

    def load_vocab(self):
        with open(self.vocab_path, "r") as file:
            self.vocab = json.load(file)

        self.reverse_vocab = {value: key for key, value in self.vocab.items()}

    def load_model(self):
        checkpoint = torch.load(self.model_path, map_location = self.device, weights_only = True)
        self.transformer = Transformer(
            checkpoint["src_vocab_size"],
            checkpoint["tgt_vocab_size"],
            checkpoint["d_model"],
            checkpoint["num_heads"],
            checkpoint["num_layers"],
            checkpoint["d_ff"],
            checkpoint["max_seq_length"],
            checkpoint["dropout"]
        )

        self.max_seq_length = checkpoint["max_seq_length"]
        self.transformer.load_state_dict(checkpoint["model_state_dict"])
        self.transformer.to(self.device)
        self.transformer.eval()

    def tokenize_imput(self, text):
        return re.findall(r"\w+|[^\w\s]", str(text).lower())

    def encode_input(self, text):
        tokens = self.tokenize_imput(text)

        encoded = [
            self.vocab.get(token, 1)
            for token in tokens
        ]

        encoded.append(3)

        return torch.tensor([encoded], dtype = torch.long, device = self.device)

    def decode_response(self, tokens):
        words = []

        for token in tokens:
            token = token.item()

            if token == 3:
                break

            if token in (0, 1, 2):
                continue

            words.append(self.reverse_vocab.get(token, "<UNK>"))

        return " ".join(words)

    def generate_response(self, text):
        src = self.encode_input(text)

        tgt = torch.tensor([[2]], dtype = torch.long, device = self.device)

        with torch.no_grad():
            for _ in range(self.max_seq_length - 1):
                output = self.transformer(src, tgt)
                probabilities = torch.softmax(output[:, -1, :] / 0.8, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)

                if next_token.item() == 3:
                    break

                tgt = torch.cat([tgt, next_token.unsqueeze(1)], dim = 1)

            return self.decode_response(tgt[0][1:])

    def chat(self):
        print("Pokémon Chatbot")
        print("Type 'exit' to quit.")

        while True:
            user_input = input("\nYou: ")

            if user_input.lower() == "exit":
                print("Goodbye!")
                break

            response = self.generate_response(user_input)

            print("Bot:", response)