import numpy as np
import json
import jsonlines
import os
import sentencepiece as spm
import tqdm
import csv


# cut the packets data into basic blocks
def cut_to_block(pkt, length):
    result = [pkt[i:i + length] for i in range(0, len(pkt), length)]
    remanent_count = len(result[0]) % 4
    if remanent_count == 0:
        pass
    else:
        result = [
            pkt[i:i + length + remanent_count]
            for i in range(0, len(pkt), length + remanent_count)
        ]
    return result


# build 2-gram words from the packets
def preprocess(data_dir, words_path):
    '''Preprocess the data into words and save it into a file'''
    for path, _, files in os.walk(data_dir):
        for file in files:
            file_name = os.path.join(path, file)
            words = []
            with jsonlines.open(file_name, "r") as f:
                for i, line in enumerate(f):
                    packets = line['packets']
                    for pkt in packets:
                        sentence = cut_to_block(pkt, 1)
                        num_tokens = 0
                        for sub_string_index in range(len(sentence)):
                            if sub_string_index != (len(sentence) - 1):
                                num_tokens += 1
                                merge_word_bigram = sentence[
                                    sub_string_index] + sentence[
                                        sub_string_index + 1]
                            else:
                                break

                            words.append(merge_word_bigram)
                            words.append(' ')
                        words.append('\n')
                    words.append('\n')
                    if i % 20000 == 0:
                        print(f"Finish processing {i} flows")

            with open(words_path, 'a') as f:
                for word in words:
                    f.write(word)
            print(
                f"Finish processing {file_name}, {len(words)} bigrams in total"
            )


def train_sentencepiece(input_text_path,
                        model_prefix,
                        vocab_size=10000,
                        character_coverage=1.0,
                        user_defined_symbols=None):
    """
    use sentencepiece to train tokenizer
    """
    if user_defined_symbols is None:
        user_defined_symbols = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']

    spm.SentencePieceTrainer.train(
        input=input_text_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=character_coverage,
        model_type='bpe',
        input_sentence_size=-1,  # use all data
        shuffle_input_sentence=True,
        normalization_rule_name='identity',  # no normalization
        minloglevel=0,
        user_defined_symbols=user_defined_symbols)

    print(f"Model saved as {model_prefix}.model and {model_prefix}.vocab")


data_path = "./data/toy"
word_path = "./data/toy/words.txt"
model_prefix = 'spm_toy'
preprocess(data_path, word_path)
train_sentencepiece(word_path, model_prefix, vocab_size=14043)
