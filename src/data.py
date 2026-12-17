"""Loading and splitting shared by every task."""
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from config import SAMPLE_CSV, SEED, TEST_SIZE, OPENING_CHARS


def load(path=SAMPLE_CSV):
    df = pd.read_csv(path)
    df["narrative"] = df["narrative"].fillna("").astype(str)
    return df


def opening(text, n=OPENING_CHARS):
    return text[:n]


def stratified_split(df):
    return train_test_split(df, test_size=TEST_SIZE, random_state=SEED, stratify=df["desk"])


def grouped_split(df):
    """Rows sharing the same first 60 chars always land on the same side."""
    groups = df["narrative"].map(opening)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    tr, te = next(gss.split(df, df["desk"], groups))
    return df.iloc[tr], df.iloc[te]
