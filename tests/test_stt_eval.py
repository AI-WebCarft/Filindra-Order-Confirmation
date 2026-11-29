import csv

import numpy as np

from voice_secretary.audio import save_audio
from voice_secretary.evaluation.stt_eval import evaluate_stt, read_manifest
from voice_secretary.stt.base import STTModel, STTResult


class ScriptedSTT(STTModel):
    name = "scripted"

    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)

    def transcribe(self, audio, sr):
        return STTResult(self.outputs.pop(0), audio.size / sr, self.name)


def test_evaluate_from_manifest(tmp_path):
    root = tmp_path / "repo"
    audio_dir = root / "data" / "audio_eval" / "L01"
    for i in range(2):
        save_audio(audio_dir / f"p{i}.wav", np.zeros(16000, dtype=np.float32), 16000)
    manifest = root / "data" / "audio_eval" / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code_locuteur", "fichier", "texte"])
        w.writeheader()
        w.writerow({"code_locuteur": "L01", "fichier": "data/audio_eval/L01/p0.wav",
                    "texte": "je veux annuler la commande 1042"})
        w.writerow({"code_locuteur": "L01", "fichier": "data/audio_eval/L01/p1.wav", "texte": "code postal 20250"})
    items = read_manifest(manifest)
    assert items[0][0].exists()
    report = evaluate_stt(ScriptedSTT(["je veux annuler la commande mille quarante-deux", "code postal 2250"]),
                          items, "equipe")
    assert report["n"] == 2 and report["exactitude_nombres"] == 0.5
    assert 0 < report["wer"] < 0.3 and report["rtf"] >= 0
    assert report["erreurs_exemples"] == [{"reference": "code postal 20250", "transcription": "code postal 2250"}]
