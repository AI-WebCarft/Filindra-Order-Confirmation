"""Sélection EXACTE et indépendante de l'ordre des lignes, MLS French (plan B, §4.2 b).

Vérifié le 01/12/2026 sur l'API Hugging Face : les lignes du train ne sont PAS triées par `id` et un même
locuteur réapparaît dans des shards éloignés (ex. 12709 vers les lignes 40 000 et 258 190). La sélection se
fait donc sur l'index complet des 34 shards (métadonnées), avant toute extraction d'audio.

Pour chaque locuteur : segments classés par rang de tirage du livre, puis n° de segment, gardés tant que la
somme des `audio_duration` reste ≤ plafond. Le premier segment qui dépasserait est exclu, ainsi que les suivants.
"""

from __future__ import annotations

import math


def segment_index(seg_id: str) -> int:
    return int(seg_id.rsplit("_", 1)[1])


def check_index(rows: list[dict]) -> None:
    """Refuse un index incohérent plutôt que de produire une sélection fausse."""
    seen: set[str] = set()
    for r in rows:
        if r["id"] in seen:
            raise ValueError(f"Identifiant en double : {r['id']}")
        seen.add(r["id"])
        if r["id"].split("_")[:2] != [r["speaker_id"], r["chapter_id"]]:
            raise ValueError(f"id {r['id']} incohérent avec locuteur {r['speaker_id']} / livre {r['chapter_id']}")
        d = r["audio_duration"]
        if d is None or not math.isfinite(d) or d <= 0:
            raise ValueError(f"Durée invalide pour {r['id']} : {d}")


def select_segments(rows: list[dict], rank: dict[tuple[str, str], int], cap_seconds: float) -> list[dict]:
    """Segments retenus. Le résultat ne dépend ni de l'ordre des lignes, ni de celui des shards."""
    check_index(rows)
    by_speaker: dict[str, list[dict]] = {}
    for r in rows:
        if (r["speaker_id"], r["chapter_id"]) in rank:
            by_speaker.setdefault(r["speaker_id"], []).append(r)
    kept: list[dict] = []
    for speaker in sorted(by_speaker):
        total = 0.0
        ordered = sorted(by_speaker[speaker],
                         key=lambda r: (rank[(r["speaker_id"], r["chapter_id"])], segment_index(r["id"])))
        for r in ordered:
            if total + r["audio_duration"] > cap_seconds:
                break
            total += r["audio_duration"]
            kept.append(r)
    return kept


def missing_units(rows: list[dict], rank: dict[tuple[str, str], int]) -> list[tuple[str, str]]:
    """Unités (locuteur, livre) du plan absentes des données : à signaler, jamais à ignorer en silence."""
    present = {(r["speaker_id"], r["chapter_id"]) for r in rows}
    return sorted(set(rank) - present)
