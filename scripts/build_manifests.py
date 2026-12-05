from pathlib import Path

TRAIN_CLEAN_DIR = Path("data/train datasets/clean_trainset_28spk_wav")
TEST_CLEAN_DIR = Path("data/test datasets/clean_testset_wav")
MANIFEST_DIR = Path("data/manifests")

# Optional: hold out speaker IDs from train for validation (set to set() for no val split)
VAL_SPEAKERS: set[str] = set()


def get_speaker_id(utt_id: str) -> str:
    return utt_id.split("_", maxsplit=1)[0]


def main():
    assert TRAIN_CLEAN_DIR.exists(), f"Missing {TRAIN_CLEAN_DIR}"
    assert TEST_CLEAN_DIR.exists(), f"Missing {TEST_CLEAN_DIR}"

    all_train_ids = sorted(p.stem for p in TRAIN_CLEAN_DIR.glob("*.wav"))
    test_ids = sorted(p.stem for p in TEST_CLEAN_DIR.glob("*.wav"))

    train_speakers = sorted({get_speaker_id(uid) for uid in all_train_ids})
    val_ids = [uid for uid in all_train_ids if get_speaker_id(uid) in VAL_SPEAKERS]
    train_ids = [uid for uid in all_train_ids if get_speaker_id(uid) not in VAL_SPEAKERS]

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    (MANIFEST_DIR / "train_ids.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (MANIFEST_DIR / "test_ids.txt").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    if VAL_SPEAKERS:
        (MANIFEST_DIR / "val_ids.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")

    print(f"Train speakers ({len(train_speakers)}): {', '.join(train_speakers)}")
    print(f"Saved train_ids.txt: {len(train_ids)} utterances")
    if VAL_SPEAKERS:
        print(f"Saved val_ids.txt:   {len(val_ids)} utterances (speakers: {sorted(VAL_SPEAKERS)})")
    print(f"Saved test_ids.txt:  {len(test_ids)} utterances")


if __name__ == "__main__":
    main()