from CSVExtractor import CSVExtractor
from Training import Training

csvExtractor = CSVExtractor("../pokedex.csv")
src_data, tgt_data, vocab_size = csvExtractor.extract()

training = Training(src_data, tgt_data, vocab_size)
training.trainer()
training.evaluator()