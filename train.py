import pickle
import numpy as np
import tensorflow as tf

from pathlib import Path
from tqdm import tqdm

from config import (
    IMAGE_DIR,
    CAPTION_FILE,
    MODEL_DIR,
    OUTPUT_DIR,
    IMAGE_SIZE,
    EMBEDDING_DIM,
    LSTM_UNITS,
    MAX_VOCAB_SIZE,
    MAX_SEQUENCE_LENGTH,
    BATCH_SIZE,
    EPOCHS,
    RANDOM_SEED,
    VALIDATION_SPLIT,
    TEST_SPLIT,
    START_TOKEN,
    END_TOKEN,
)

from data_loader import (
    load_caption_dataframe,
    add_caption_tokens,
)

from preprocessing import (
    create_tokenizer,
    save_tokenizer,
)

from feature_extractor import CNNFeatureExtractor

from model import build_caption_model


def load_dataset():
    print("\n========== LOADING DATASET ==========")

    dataframe = load_caption_dataframe(CAPTION_FILE)

    dataframe = add_caption_tokens(
        dataframe,
        START_TOKEN,
        END_TOKEN,
    )

    print(f"Images: {dataframe['image_name'].nunique()}")
    print(f"Captions: {len(dataframe)}")

    return dataframe


def split_by_image(dataframe):
    print("\n========== SPLITTING DATASET ==========")

    image_names = dataframe["image_name"].unique().tolist()

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(image_names)

    total_images = len(image_names)

    test_count = int(total_images * TEST_SPLIT)
    validation_count = int(total_images * VALIDATION_SPLIT)

    test_images = image_names[:test_count]

    validation_images = image_names[
        test_count:test_count + validation_count
    ]

    train_images = image_names[
        test_count + validation_count:
    ]

    train_dataframe = dataframe[
        dataframe["image_name"].isin(train_images)
    ].reset_index(drop=True)

    validation_dataframe = dataframe[
        dataframe["image_name"].isin(validation_images)
    ].reset_index(drop=True)

    test_dataframe = dataframe[
        dataframe["image_name"].isin(test_images)
    ].reset_index(drop=True)

    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(validation_images)}")
    print(f"Test images: {len(test_images)}")

    print(f"Training captions: {len(train_dataframe)}")
    print(f"Validation captions: {len(validation_dataframe)}")
    print(f"Test captions: {len(test_dataframe)}")

    return (
        train_dataframe,
        validation_dataframe,
        test_dataframe,
    )


def create_features(image_names, feature_extractor, cache_file):

    print("\n========== EXTRACTING CNN FEATURES ==========")

    if cache_file.exists():

        print(f"Loading cached features from: {cache_file}")

        with open(cache_file, "rb") as file:
            features = pickle.load(file)

        print(f"Cached features loaded: {len(features)}")

        return features

    features = {}

    for image_name in tqdm(image_names):

        image_path = IMAGE_DIR / image_name

        if not image_path.exists():
            continue

        features[image_name] = (
            feature_extractor.extract_features(image_path)
        )

    with open(cache_file, "wb") as file:
        pickle.dump(features, file)

    print(f"\nFeatures extracted: {len(features)}")
    print(f"Features saved to: {cache_file}")

    return features


def create_training_sequences(
    dataframe,
    features,
    tokenizer,
):

    print("\n========== CREATING TRAINING SEQUENCES ==========")

    inputs_image = []
    inputs_caption = []
    targets = []

    sequences = tokenizer.texts_to_sequences(
        dataframe["caption"].tolist()
    )

    for index, sequence in enumerate(sequences):

        image_name = dataframe.iloc[index]["image_name"]

        if image_name not in features:
            continue

        if len(sequence) < 2:
            continue

        sequence = sequence[:MAX_SEQUENCE_LENGTH]

        caption_input = sequence[:-1]

        target_sequence = sequence[1:]

        caption_input = tf.keras.utils.pad_sequences(
            [caption_input],
            maxlen=MAX_SEQUENCE_LENGTH - 1,
            padding="post",
        )[0]

        target_sequence = tf.keras.utils.pad_sequences(
            [target_sequence],
            maxlen=MAX_SEQUENCE_LENGTH - 1,
            padding="post",
        )[0]

        inputs_image.append(
            features[image_name]
        )

        inputs_caption.append(
            caption_input
        )

        targets.append(
            target_sequence
        )

    return (
        np.asarray(inputs_image, dtype=np.float32),
        np.asarray(inputs_caption, dtype=np.int32),
        np.asarray(targets, dtype=np.int32),
    )


def main():

    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = load_dataset()

    (
        train_dataframe,
        validation_dataframe,
        test_dataframe,
    ) = split_by_image(dataframe)

    print("\n========== CREATING TOKENIZER ==========")

    tokenizer = create_tokenizer(
        train_dataframe["caption"].tolist(),
        MAX_VOCAB_SIZE,
    )

    save_tokenizer(
        tokenizer,
        MODEL_DIR / "tokenizer.pkl",
    )

    vocabulary_size = min(
        MAX_VOCAB_SIZE,
        len(tokenizer.word_index) + 1,
    )

    print(f"Vocabulary size: {vocabulary_size}")

    print("\n========== LOADING CNN FEATURE EXTRACTOR ==========")

    feature_extractor = CNNFeatureExtractor(
        image_size=IMAGE_SIZE,
    )

    train_image_names = (
        train_dataframe["image_name"].unique().tolist()
    )

    validation_image_names = (
        validation_dataframe["image_name"].unique().tolist()
    )

    train_features = create_features(
        train_image_names,
        feature_extractor,
        MODEL_DIR / "train_features.pkl",
    )

    validation_features = create_features(
        validation_image_names,
        feature_extractor,
        MODEL_DIR / "validation_features.pkl",
    )

    (
        train_images,
        train_captions,
        train_targets,
    ) = create_training_sequences(
        train_dataframe,
        train_features,
        tokenizer,
    )

    (
        validation_images,
        validation_captions,
        validation_targets,
    ) = create_training_sequences(
        validation_dataframe,
        validation_features,
        tokenizer,
    )

    print("\n========== TRAINING DATA SHAPES ==========")

    print(f"Train images: {train_images.shape}")
    print(f"Train captions: {train_captions.shape}")
    print(f"Train targets: {train_targets.shape}")

    print("\n========== VALIDATION DATA SHAPES ==========")

    print(f"Validation images: {validation_images.shape}")
    print(f"Validation captions: {validation_captions.shape}")
    print(f"Validation targets: {validation_targets.shape}")

    print("\n========== BUILDING CNN + LSTM MODEL ==========")

    model = build_caption_model(
        vocabulary_size=vocabulary_size,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
    )

    model.summary()

    print("\n========== STARTING TRAINING ==========")

    history = model.fit(
        x=[
            train_images,
            train_captions,
        ],
        y=train_targets,
        validation_data=(
            [
                validation_images,
                validation_captions,
            ],
            validation_targets,
        ),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        shuffle=True,
    )

    model.save(
        MODEL_DIR / "caption_model.keras"
    )

    with open(
        OUTPUT_DIR / "training_history.pkl",
        "wb",
    ) as file:
        pickle.dump(
            history.history,
            file,
        )

    print("\n======================================")
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("======================================")

    print(
        f"\nModel saved to: {MODEL_DIR / 'caption_model.keras'}"
    )

    print(
        f"Tokenizer saved to: {MODEL_DIR / 'tokenizer.pkl'}"
    )


if __name__ == "__main__":
    main()