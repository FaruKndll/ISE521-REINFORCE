"""İki arşivlenmiş CartPole koşusunun CSV ve JSON tutarlılığını doğrula."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / "referans_sonuclar"
SEEDS = (42, 43, 44)


def verify_run(directory):
    """Tablo III için veri sayıları ile özet ortalamaları karşılaştır."""
    summary = json.loads((directory / "ozet.json").read_text(encoding="utf-8"))
    with (directory / "cartpole.csv").open(encoding="utf-8") as stream:
        training = list(csv.DictReader(stream))
    with (directory / "degerlendirme.csv").open(encoding="utf-8") as stream:
        evaluation = list(csv.DictReader(stream))
    # Her iki yontem icin egitim ve test kayitlarini ayir.
    for method in ("Standart", "Baseline"):
        record = summary["cartpole"][method]
        scores, last = [], []
        for seed in SEEDS:
            train = [float(row["reward"]) for row in training
                     if row["method"] == method and int(row["seed"]) == seed]
            test = [float(row["reward"]) for row in evaluation
                    if row["method"] == method and int(row["seed"]) == seed]
            assert len(train) == 640 and len(test) == 20
            assert all(1 <= score <= 500 for score in train + test)
            scores.append(mean(test))
            last.extend(train[-80:])
        assert all(math.isclose(a, b) for a, b in
                   zip(scores, record["eval_seed_means"]))
        assert math.isclose(mean(scores), record["eval_mean"])
        assert math.isclose(mean(last), record["last_80_training_mean"])
        print(f"{method}: {mean(scores):.2f} test / {mean(last):.2f} son 80")
    print("Arşiv CSV dosyaları ve JSON özetleri tutarlı.")


def main():
    """İlk koşuyu ve öğrencinin son koşusunu ayrı ayrı doğrula."""
    for folder in ("ilk_calistirma", "ogrenci_tekrar"):
        print(f"\n{folder}")
        verify_run(BASE / folder)


if __name__ == "__main__":
    main()
