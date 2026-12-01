"""Index puis extraction des shards MLS : reprenable, écritures atomiques, suppression réelle.

Les accès réseau sont injectés (`open_remote`, `download`) : les tests utilisent de vrais fichiers Parquet locaux.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.parquet as pq

INDEX_COLS = ["id", "speaker_id", "chapter_id", "audio_duration"]
OUT_COLS = ["id", "speaker_id", "chapter_id", "audio_duration", "transcript", "audio"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def publish(src: Path, dst: Path) -> None:
    """Copie vers Drive puis renomme : un fichier final est toujours complet, même après une coupure."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != src.stat().st_size:
        raise OSError(f"Copie incomplète : {dst}")
    os.replace(tmp, dst)


def write_table(table: pa.Table, dst: Path, work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / dst.name
    pq.write_table(table, tmp)
    publish(tmp, dst)
    tmp.unlink()


def with_download(name: str, download: Callable[[str, Path], Path], work: Path, fn):
    """Télécharge dans un dossier propre au shard, puis supprime TOUT ce dossier, même en cas d'erreur."""
    folder = work / "shard"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    try:
        return fn(Path(download(name, folder)))
    finally:
        shutil.rmtree(folder)


def _read_index(source) -> pa.Table:
    with pq.ParquetFile(source, pre_buffer=False) as f:
        schema = f.schema_arrow
        missing = set(OUT_COLS) - set(schema.names)
        if missing:
            raise ValueError(f"Colonnes absentes : {sorted(missing)}")
        audio = schema.field("audio").type
        if not pa.types.is_struct(audio) or audio.get_field_index("bytes") < 0:
            raise ValueError(f"Colonne audio inattendue : {audio}")
        return f.read(columns=INDEX_COLS)


def index_shard(name: str, dst: Path, work: Path, open_remote, download, log=print) -> None:
    """Enregistre l'index d'un shard (sans audio). Déjà fait → rien à télécharger."""
    if dst.exists():
        return
    table = None
    if open_remote is not None:
        try:
            with open_remote(name) as f:
                table = _read_index(f)
        except Exception as exc:
            # schéma inattendu ou réseau : le fichier complet tranche (il lèvera l'erreur de schéma s'il y en a une)
            log(f"{name} : lecture distante impossible ({type(exc).__name__}: {exc}) → téléchargement du fichier")
    if table is None:
        table = with_download(name, download, work, _read_index)
    write_table(table, dst, work)


def load_index(names: list[str], paths: list[Path]) -> list[dict]:
    rows = []
    for name, path in zip(names, paths, strict=True):
        for i, r in enumerate(pq.read_table(path).to_pylist()):
            rows.append({**r, "speaker_id": str(r["speaker_id"]), "chapter_id": str(r["chapter_id"]),
                         "shard": name, "ligne": i})
    return rows


def part_is_valid(part: Path, receipt: Path, name: str, ids: list[str]) -> bool:
    """Une part n'est sautée que si elle est lisible, intacte, et contient exactement les segments attendus."""
    try:
        r = json.loads(receipt.read_text(encoding="utf-8"))
        if r["fichier"] != name or r["octets_part"] != part.stat().st_size or r["sha256_part"] != sha256(part):
            return False
        return pq.read_table(part, columns=["id"]).column("id").to_pylist() == ids
    except (OSError, ValueError, KeyError, pa.ArrowException):
        return False


def extract_shard(name: str, wanted: list[dict], part: Path, receipt: Path, work: Path, download) -> dict:
    """Extrait les lignes retenues d'un shard ; renvoie son reçu (taille, SHA-256, nombre de lignes)."""
    wanted = sorted(wanted, key=lambda r: r["ligne"])
    ids = [r["id"] for r in wanted]
    if part_is_valid(part, receipt, name, ids):
        return json.loads(receipt.read_text(encoding="utf-8"))
    lines = {r["ligne"] for r in wanted}

    def run(local: Path) -> dict:
        pieces, offset = [], 0
        with pq.ParquetFile(local) as f:
            schema = pa.schema([f.schema_arrow.field(c) for c in OUT_COLS])
            for batch in f.iter_batches(batch_size=256, columns=OUT_COLS):
                t = pa.Table.from_batches([batch]).select(OUT_COLS)
                take = [i for i in range(t.num_rows) if offset + i in lines]
                if take:
                    pieces.append(t.take(pa.array(take)))
                offset += t.num_rows
        table = pa.concat_tables(pieces) if pieces else schema.empty_table()
        if table.column("id").to_pylist() != ids:
            raise ValueError(f"{name} : les lignes extraites ne correspondent pas à l'index")
        if any(not a or not a["bytes"] for a in table.column("audio").to_pylist()):
            raise ValueError(f"{name} : audio vide")
        table = table.append_column("shard", pa.array([name] * table.num_rows, pa.string()))
        table = table.append_column("ligne", pa.array([r["ligne"] for r in wanted], pa.int64()))
        info = {"fichier": name, "octets": local.stat().st_size, "sha256": sha256(local),
                "lignes_retenues": len(ids)}
        write_table(table, part, work)
        info |= {"octets_part": part.stat().st_size, "sha256_part": sha256(part)}
        tmp = work / receipt.name
        tmp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        publish(tmp, receipt)                      # écrit en dernier : atteste une part complète
        tmp.unlink()
        return info

    return with_download(name, download, work, run)
