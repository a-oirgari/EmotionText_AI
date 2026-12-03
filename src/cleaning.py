import re

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(text):
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = NON_LETTER_RE.sub("", text)
    text = SPACES_RE.sub(" ", text).strip()

    return text


def clean_dataframe(df):
    n0 = len(df)

    df = df.dropna(subset=["text", "label"]).copy()
    df = df[df["label"].between(0, 5)]

    df["clean_text"] = df["text"].apply(clean_text)

    df = df[df["clean_text"] != ""]

    df = df.drop_duplicates(subset=["clean_text", "label"])

    df = df.drop_duplicates(subset="clean_text", keep=False)

    print(f"{n0 - len(df)} messages supprimés ({n0} -> {len(df)})")

    return df.reset_index(drop=True)