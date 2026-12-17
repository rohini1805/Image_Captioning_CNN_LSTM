import pickle
from pathlib import Path

import tensorflow as tf


def create_tokenizer(
    captions: list[str],
    max_vocab_size: int,
):

    tokenizer = tf.keras.preprocessing.text.Tokenizer(
        num_words=max_vocab_size,
        oov_token="<unk>",
    )

    tokenizer.fit_on_texts(captions)

    return tokenizer


def save_tokenizer(
    tokenizer,
    output_path: Path,
):

    with open(output_path, "wb") as file:
        pickle.dump(tokenizer, file)


def load_tokenizer(input_path: Path):

    with open(input_path, "rb") as file:
        return pickle.load(file)