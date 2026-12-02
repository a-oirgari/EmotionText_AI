from datasets import load_dataset
from src.config import RAW_DIR, EMOTIONS


def load_emotion():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("dair-ai/emotion")
    data = {}
    for split in ["train", "validation", "test"]:
        df = dataset[split].to_pandas()
        df["emotion"] = df["label"].map(lambda i: EMOTIONS[i] if 0 <= i < 6 else None)
        df.to_csv(RAW_DIR / f"{split}.csv", index=False)
        data[split] = df
    return data