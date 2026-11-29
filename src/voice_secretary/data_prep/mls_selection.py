"""Application EXACTE du plafond par locuteur sur MLS French (plan B, §4.2 b).

Ce module n'a aucune dépendance (stdlib) : `tools/make_notebooks.py` copie sa source telle quelle
dans notebooks/03_stt_data_prep.ipynb, si bien que la logique testée ici est celle exécutée sur Colab.

Principe :
- les lignes arrivent shard par shard, triées par `id` (« locuteur_livre_segment », ordre des chaînes) ;
- les segments d'un locuteur sont donc contigus : seul le locuteur de la dernière ligne d'un shard
  peut se poursuivre dans le shard suivant ;
- quand un locuteur est complet, ses segments sont classés (rang de tirage de son unité, puis n° de
  segment) et gardés tant que la somme des `audio_duration` reste ≤ plafond ; le premier segment qui
  ferait dépasser le plafond est exclu, ainsi que tous les suivants.
"""

from __future__ import annotations


class SpeakerCapSelector:
    def __init__(self, rank: dict[tuple[str, str], int], cap_seconds: float) -> None:
        self.rank = rank                    # (speaker_id, chapter_id) → ordre de tirage de l'unité
        self.cap = cap_seconds
        self.buffer: dict[str, list[dict]] = {}
        self.last_id: str | None = None
        self.finished: set[str] = set()

    @staticmethod
    def segment_index(seg_id: str) -> int:
        return int(seg_id.rsplit("_", 1)[1])

    def add_shard(self, rows: list[dict]) -> list[dict]:
        """Ajoute les lignes d'un shard (toutes, triées) ; renvoie les segments retenus des locuteurs complets."""
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        if ids != sorted(ids):
            raise ValueError("Lignes du shard non triées par id : utiliser la méthode en deux passes.")
        if self.last_id is not None and ids[0] < self.last_id:
            raise ValueError("Shards non ordonnés : utiliser la méthode en deux passes.")
        self.last_id = ids[-1]
        for r in rows:
            spk, chap = str(r["speaker_id"]), str(r["chapter_id"])
            if (spk, chap) not in self.rank:
                continue
            if spk in self.finished:
                raise ValueError(f"Locuteur {spk} réapparu après sa clôture : segments non contigus.")
            self.buffer.setdefault(spk, []).append({**r, "speaker_id": spk, "chapter_id": chap})
        still_open = ids[-1].split("_")[0]
        kept: list[dict] = []
        for spk in [s for s in list(self.buffer) if s != still_open]:
            kept.extend(self._finalize(spk))
        return kept

    def flush(self) -> list[dict]:
        """À appeler après le dernier shard."""
        kept: list[dict] = []
        for spk in list(self.buffer):
            kept.extend(self._finalize(spk))
        return kept

    def _finalize(self, speaker: str) -> list[dict]:
        rows = sorted(self.buffer.pop(speaker),
                      key=lambda r: (self.rank[(r["speaker_id"], r["chapter_id"])], self.segment_index(r["id"])))
        self.finished.add(speaker)
        total, kept = 0.0, []
        for r in rows:
            if total + r["audio_duration"] > self.cap:
                break
            total += r["audio_duration"]
            kept.append(r)
        return kept
