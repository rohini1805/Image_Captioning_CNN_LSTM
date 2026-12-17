from pathlib import Path
import pandas as pd


def load_caption_dataframe(caption_file: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(
        caption_file,
        sep="\t",
        header=None,
        names=["image_name", "caption"],
    )

    dataframe["image_name"] = (
        dataframe["image_name"]
        .astype(str)
        .str.strip()
    )

    dataframe["caption"] = (
        dataframe["caption"]
        .astype(str)
        .str.strip()
    )

    return dataframe


def add_caption_tokens(dataframe, start_token, end_token):
    dataframe = dataframe.copy()

    dataframe["caption"] = (
        start_token
        + " "
        + dataframe["caption"]
        + " "
        + end_token
    )

    return dataframe


def get_unique_image_names(dataframe):
    return dataframe["image_name"].unique().tolist()