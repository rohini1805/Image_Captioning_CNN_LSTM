from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input


class CNNFeatureExtractor:
    """
    Extract image features using pretrained ResNet50.
    """

    def __init__(
        self,
        image_size=(224, 224),
    ):

        self.image_size = image_size

        self.model = ResNet50(
            weights="imagenet",
            include_top=False,
            pooling="avg",
        )

        self.model.trainable = False

    def preprocess_image(
        self,
        image_path: Path,
    ) -> np.ndarray:

        image = tf.keras.utils.load_img(
            image_path,
            target_size=self.image_size,
        )

        image_array = tf.keras.utils.img_to_array(image)

        image_array = np.expand_dims(
            image_array,
            axis=0,
        )

        image_array = preprocess_input(
            image_array
        )

        return image_array

    def extract_features(
        self,
        image_path: Path,
    ) -> np.ndarray:

        image_array = self.preprocess_image(
            image_path
        )

        features = self.model.predict(
            image_array,
            verbose=0,
        )

        return features[0]