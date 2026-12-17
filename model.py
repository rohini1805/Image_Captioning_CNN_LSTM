import tensorflow as tf
from tensorflow.keras import layers


def build_caption_model(
    vocabulary_size: int,
    max_sequence_length: int,
    embedding_dim: int,
    lstm_units: int,
) -> tf.keras.Model:

    # -------------------------
    # IMAGE INPUT
    # -------------------------

    image_input = layers.Input(
        shape=(2048,),
        name="image_features",
    )

    image_embedding = layers.Dense(
        embedding_dim,
        activation="relu",
        name="image_embedding",
    )(image_input)

    image_embedding = layers.RepeatVector(
        max_sequence_length - 1
    )(image_embedding)

    # -------------------------
    # CAPTION INPUT
    # -------------------------

    caption_input = layers.Input(
        shape=(max_sequence_length - 1,),
        name="caption_input",
    )

    word_embedding = layers.Embedding(
        input_dim=vocabulary_size,
        output_dim=embedding_dim,
        mask_zero=True,
        name="word_embedding",
    )(caption_input)

    # -------------------------
    # COMBINE IMAGE + TEXT
    # -------------------------

    combined = layers.Concatenate(
        axis=-1,
        name="feature_fusion",
    )(
        [
            image_embedding,
            word_embedding,
        ]
    )

    # -------------------------
    # LSTM
    # -------------------------

    lstm_output = layers.LSTM(
        lstm_units,
        return_sequences=True,
        name="caption_lstm",
    )(combined)

    # -------------------------
    # WORD PREDICTION
    # -------------------------

    output = layers.Dense(
        vocabulary_size,
        activation="softmax",
        name="word_prediction",
    )(lstm_output)

    model = tf.keras.Model(
        inputs=[
            image_input,
            caption_input,
        ],
        outputs=output,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model