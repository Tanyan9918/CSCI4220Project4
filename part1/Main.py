from CSVExtractor import CSVExtractor
from Training import Training
from GenerateChat import GenerateChat
import torch
import os


def main():
    print("Pokémon Transformer Chatbot")
    print("1. Train Model")
    print("2. Start Chatbot")

    choice = input("Select an option: ")

    if choice == "1":
        csvExtractor = CSVExtractor("../pokedex.csv")

        src_data, tgt_data, vocab_size = csvExtractor.extract()

        training = Training(src_data, tgt_data, vocab_size)

        training.trainer()

        print("Model training complete!")

    elif choice == "2":
        if not os.path.exists("transformer.pth"):
            print("No trained model found. Train the model first.")
            return

        if not os.path.exists("vocabulary.json"):
            print("Vocabulary file not found. Process the dataset first.")
            return

        chatbot = GenerateChat(
            "transformer.pth",
            "vocabulary.json"
        )

        chatbot.chat()

    else:
        print("Invalid option. Please select 1 or 2.")


if __name__ == "__main__":
    main()