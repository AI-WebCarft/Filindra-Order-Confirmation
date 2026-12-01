"""Préparation de SIWIS neutre (TTS) : téléchargement vérifié, inventaire strict, découpage, FLAC 22,05 kHz.

Structure, taille et MD5 relevés le 01/12/2026 dans l'index du ZIP et l'API DataShare (sans audio). Rien n'est
supposé au-delà : tout écart arrête la préparation. Reprenable, écritures atomiques (`mls_extract.publish`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import shutil
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from voice_secretary.data_prep.mls_extract import publish, sha256

ZIP_URL = "https://datashare.ed.ac.uk/bitstreams/64de089d-0ad5-45cb-a1c0-b6b39ecf6225/download"
ZIP_BYTES = 2_868_830_753
ZIP_MD5 = "4328f1e7b731fc6dd0654947221d1a18"          # publié par l'API DataShare
ROOT = "SiwisFrenchSpeechSynthesisDatabase"
EXPECTED = {("1", "parl"): 4500, ("2", "book"): 3500, ("2", "siwis"): 75, ("2", "sus"): 100}

SRC_SR, SR, MAX_S = 44100, 22050, 10.0
SEED, HELD_OUT, PER_PART = 42, 0.05, 500               # 5 % dev + 5 % test par type (validé le 01/12/2026)
FIELDS = ["id", "type", "partie", "echantillons_44k", "duree_s", "crete", "texte", "split", "part"]
_WAV = re.compile(rf"{ROOT}/wavs/part(\d)/(neut_(parl|book|siwis|sus)_s\d\d_\d{{4}})\.wav")


# ------------------------------------------------------------------------------ téléchargement
def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class AccessRefused(RuntimeError):
    """Refus du serveur : on n'insiste pas et on ne contourne pas (pas un OSError, donc jamais relancé)."""


class _SameHost(urllib.request.HTTPRedirectHandler):
    """Les redirections de DataShare restent sur le même serveur ; toute autre destination est refusée."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if (new.scheme, new.netloc) != (old.scheme, old.netloc):
            raise AccessRefused(f"Redirection vers un autre serveur refusée : {new.scheme}://{new.netloc}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(req):
    """Ouvre l'URL. Réponse 4xx (sauf 408) → arrêt immédiat avec diagnostic, sans cookie ni jeton."""
    try:
        return urllib.request.build_opener(_SameHost).open(req, timeout=120)
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code >= 500 or exc.code == 408:
                raise OSError(f"HTTP {exc.code} {exc.reason}") from None
            try:
                body = " ".join(exc.read(2000).decode("utf-8", "replace").split())[:300]
            except OSError:
                body = ""
            shown = {k: exc.headers[k] for k in ("Server", "Via", "Content-Type", "Retry-After", "X-RateLimit-Limit",
                                                 "X-RateLimit-Remaining") if exc.headers.get(k)}
            raise AccessRefused(f"HTTP {exc.code} {exc.reason} – arrêt immédiat, aucune relance.\n"
                                f"URL finale : {exc.url}\nEn-têtes : {shown}\nRéponse : {body}\n"
                                "Ne pas contourner : suivre « Accès refusé » dans docs/GUIDE_COLAB.md.") from None


def _fetch(url: str, partial: Path, size: int) -> None:
    """Complète `partial`. Un serveur qui ignore la reprise fait repartir de zéro."""
    done = partial.stat().st_size if partial.exists() else 0
    if done > size:
        partial.unlink()
        done = 0
    if done == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-download"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    with _open(req) as r:
        if r.status == 206:
            if r.headers.get("Content-Range") != f"bytes {done}-{size - 1}/{size}":
                raise ValueError(f"Reprise incohérente : {r.headers.get('Content-Range')}")
            mode = "ab"
        elif r.status == 200:
            if int(r.headers.get("Content-Length") or -1) != size:
                raise ValueError(f"Taille annoncée inattendue : {r.headers.get('Content-Length')} (attendu {size})")
            mode = "wb"
        else:
            raise ValueError(f"Réponse HTTP inattendue : {r.status}")
        with open(partial, mode) as f:
            while b := r.read(1 << 22):
                f.write(b)


def download_zip(dst: Path, url: str = ZIP_URL, size: int = ZIP_BYTES, md5: str = ZIP_MD5,
                 attempts: int = 20, wait: float = 10, log=print) -> Path:
    """Renvoie un ZIP dont la taille ET le MD5 officiels sont vérifiés ; sinon lève une erreur."""
    if dst.exists():
        if dst.stat().st_size == size and _md5(dst) == md5:
            return dst
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + ".partiel")
    stalled = 0
    for i in range(attempts):
        before = partial.stat().st_size if partial.exists() else 0
        try:
            _fetch(url, partial, size)
        except OSError as exc:                         # réseau : on reprend là où on s'est arrêté
            log(f"coupure ({type(exc).__name__}: {exc})")
        if partial.exists() and partial.stat().st_size == size:
            break
        log(f"tentative {i + 1}/{attempts} : {partial.stat().st_size if partial.exists() else 0} / {size} octets")
        now = partial.stat().st_size if partial.exists() else 0
        stalled = 0 if now > before else stalled + 1
        if stalled == 5:
            raise OSError("Téléchargement incomplet : 5 tentatives sans aucun progrès, réessayer plus tard")
        time.sleep(wait)
    else:
        raise OSError("Téléchargement incomplet : relancer la cellule (il reprendra)")
    if _md5(partial) != md5:
        partial.unlink()
        raise ValueError("MD5 différent de celui publié : fichier supprimé, relancer la cellule")
    partial.replace(dst)
    return dst


def import_zip(src: Path, dst: Path, size: int = ZIP_BYTES, md5: str = ZIP_MD5) -> Path:
    """ZIP officiel déposé à la main sur Drive : mêmes contrôles. Le dépôt n'est jamais modifié ni supprimé."""
    if dst.exists() and dst.stat().st_size == size and _md5(dst) == md5:
        return dst
    if src.stat().st_size != size:
        raise ValueError(f"{src} : {src.stat().st_size} octets au lieu de {size} (envoi incomplet ?)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + ".depot")
    shutil.copyfile(src, partial)
    if _md5(partial) != md5:
        partial.unlink()
        raise ValueError(f"{src} : MD5 différent de celui publié par DataShare, fichier refusé")
    partial.replace(dst)
    return dst


# ------------------------------------------------------------------------------ inventaire
def inventory(z: zipfile.ZipFile, expected: dict = EXPECTED) -> list[dict]:
    """Enregistrements neutres de la locutrice principale, chemins complets imposés (ni __MACOSX, ni parties 3–5)."""
    names = z.namelist()
    if len(set(names)) != len(names):
        raise ValueError("Noms en double dans le ZIP")
    rows, counts = [], {}
    for n in names:
        if m := _WAV.fullmatch(n):
            part, stem, kind = m.groups()
            rows.append({"id": stem, "type": kind, "partie": part, "wav": n,
                         "txt": f"{ROOT}/text/part{part}/{stem}.txt"})
            counts[part, kind] = counts.get((part, kind), 0) + 1
    if counts != expected:
        raise ValueError(f"Inventaire neutre inattendu : {counts} au lieu de {expected}")
    missing = [r["txt"] for r in rows if r["txt"] not in set(names)]
    if missing:
        raise ValueError(f"{len(missing)} textes absents : {missing[:3]}")
    return sorted(rows, key=lambda r: r["id"])


def text_key(text: str) -> str:
    """Clé de comparaison : deux textes égaux à la casse, aux accents et à la ponctuation près sont un doublon."""
    return "".join(c for c in unicodedata.normalize("NFKD", text).casefold() if c.isalnum())


def read_text(raw: bytes, name: str) -> str:
    text = " ".join(unicodedata.normalize("NFC", raw.decode("utf-8-sig")).split())    # UTF-8 strict
    if not text_key(text) or "�" in text:
        raise ValueError(f"{name} : texte vide ou illisible")
    return text


def read_wav(raw: bytes, name: str):
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw)) as f:
        fmt = (f.samplerate, f.channels, f.subtype)
        if fmt != (SRC_SR, 1, "PCM_16"):
            raise ValueError(f"{name} : format {fmt} au lieu de ({SRC_SR}, 1, 'PCM_16')")
        y = f.read(dtype="float32")
        if len(y) != f.frames or not len(y):
            raise ValueError(f"{name} : audio vide ou tronqué")
    if not abs(y).max() > 0:
        raise ValueError(f"{name} : silence numérique")
    return y


def assign_splits(rows: list[dict], seed: int = SEED, rate: float = HELD_OUT) -> None:
    """Découpage propre au projet (SIWIS n'en fournit pas) : par type, reproductible, un texte = un seul split."""
    groups: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        groups.setdefault(text_key(r["texte"]), []).append(r)
    by_type: dict[str, list[str]] = {}
    for key, g in groups.items():
        by_type.setdefault(g[0]["type"], []).append(key)
    for keys in by_type.values():
        keys.sort(key=lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())
        n = math.ceil(rate * len(keys))
        for i, k in enumerate(keys):
            for r in groups[k]:
                r["split"] = "test" if i < n else "dev" if i < 2 * n else "train"


def build_index(z: zipfile.ZipFile, dst: Path, work: Path, expected: dict = EXPECTED) -> list[dict]:
    """Lit tous les audios neutres (CRC contrôlé par zipfile), filtre ≤ 10 s, découpe et publie l'index."""
    rows = []
    for r in inventory(z, expected):
        y = read_wav(z.read(r["wav"]), r["wav"])
        if len(y) > MAX_S * SRC_SR:
            continue
        rows.append({"id": r["id"], "type": r["type"], "partie": r["partie"], "echantillons_44k": len(y),
                     "duree_s": round(len(y) / SRC_SR, 4), "crete": round(float(abs(y).max()), 4),
                     "texte": read_text(z.read(r["txt"]), r["txt"])})
    assign_splits(rows)
    for i, r in enumerate(rows):
        r["part"] = f"siwis_neut_{i // PER_PART:03d}.parquet"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / dst.name
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    publish(tmp, dst)
    _write_json({"sha256": sha256(tmp), "lignes": len(rows), "zip_md5": ZIP_MD5, "graine": SEED,
                 "part_dev": HELD_OUT, "part_test": HELD_OUT}, dst.with_suffix(".json"), work)
    tmp.unlink()
    return load_index(dst)


def _write_json(obj: dict, dst: Path, work: Path) -> None:
    tmp = work / dst.name
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    publish(tmp, dst)
    tmp.unlink()


def load_index(path: Path) -> list[dict] | None:
    """Index publié et intact, sinon None (il sera reconstruit à l'identique depuis le ZIP)."""
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["sha256"] != sha256(path):
            return None
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != meta["lignes"]:
            return None
        return [{**r, "echantillons_44k": int(r["echantillons_44k"]), "duree_s": float(r["duree_s"])} for r in rows]
    except (OSError, ValueError, KeyError):
        return None


# ------------------------------------------------------------------------------ audio
def to_flac(y) -> bytes:
    import librosa
    import numpy as np
    import soundfile as sf

    y = np.clip(librosa.resample(y, orig_sr=SRC_SR, target_sr=SR, res_type="soxr_hq"), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def parts_of(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["part"], []).append(r)
    return out


def _digest(rows: list[dict]) -> str:
    """Empreinte des lignes attendues : une part issue d'un autre index n'est jamais acceptée."""
    return hashlib.sha256(json.dumps([[str(r[k]) for k in FIELDS] for r in rows]).encode()).hexdigest()


def part_is_valid(part: Path, receipt: Path, rows: list[dict]) -> bool:
    try:
        r = json.loads(receipt.read_text(encoding="utf-8"))
        return r["lignes_sha256"] == _digest(rows) and r["octets"] == part.stat().st_size \
            and r["sha256"] == sha256(part)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_part(z: zipfile.ZipFile, rows: list[dict], part: Path, receipt: Path, work: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if part_is_valid(part, receipt, rows):
        return
    out = []
    for r in rows:
        name = f"{ROOT}/wavs/part{r['partie']}/{r['id']}.wav"
        y = read_wav(z.read(name), name)
        if len(y) != r["echantillons_44k"]:
            raise ValueError(f"{name} : durée différente de l'index")
        out.append({"id": r["id"], "split": r["split"], "texte": r["texte"], "audio": to_flac(y)})
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / part.name
    pq.write_table(pa.Table.from_pylist(out), tmp, compression="none")       # FLAC déjà compressé
    info = {"lignes_sha256": _digest(rows), "octets": tmp.stat().st_size, "sha256": sha256(tmp)}
    publish(tmp, part)
    tmp.unlink()
    _write_json(info, receipt, work)                   # écrit en dernier : atteste une part complète


def final_check(rows: list[dict], out_dir: Path, receipts: Path) -> dict:
    """Relit TOUT depuis la destination : empreintes, contenu, décodage FLAC complet. Lève une erreur au moindre écart."""
    import pyarrow.parquet as pq
    import soundfile as sf

    parts = parts_of(rows)
    extra = {p.name for p in out_dir.glob("*.parquet")} - set(parts)
    if extra:
        raise ValueError(f"Fichiers inattendus dans {out_dir} : {sorted(extra)}")
    total = 0
    for name, expected in parts.items():
        if not part_is_valid(out_dir / name, receipts / f"{name}.json", expected):
            raise ValueError(f"{name} : part absente ou abîmée, relancer le notebook")
        got = pq.read_table(out_dir / name).to_pylist()
        if [(g["id"], g["split"], g["texte"]) for g in got] != [(r["id"], r["split"], r["texte"]) for r in expected]:
            raise ValueError(f"{name} : contenu différent de l'index")
        for g, r in zip(got, expected, strict=True):
            with sf.SoundFile(io.BytesIO(g["audio"])) as f:
                fmt, n = (f.format, f.samplerate, f.channels, f.subtype), len(f.read(dtype="int16"))
            if fmt != ("FLAC", SR, 1, "PCM_16") or abs(n - r["echantillons_44k"] / 2) > 1:
                raise ValueError(f"{g['id']} : FLAC inattendu {fmt}, {n} échantillons")
        total += (out_dir / name).stat().st_size
    keys: dict[str, set] = {}
    for r in rows:
        keys.setdefault(text_key(r["texte"]), set()).add(r["split"])
    if any(len(s) > 1 for s in keys.values()):
        raise ValueError("Un même texte figure dans deux splits")
    splits = {s: {"segments": sum(r["split"] == s for r in rows),
                  "heures": round(sum(r["duree_s"] for r in rows if r["split"] == s) / 3600, 3)}
              for s in ("train", "dev", "test")}
    if not all(v["segments"] for v in splits.values()):
        raise ValueError(f"Split vide : {splits}")
    return {"segments": len(rows), "heures": round(sum(r["duree_s"] for r in rows) / 3600, 3),
            "textes_distincts": len(keys), "splits": splits, "parts": len(parts), "octets": total}


def require_space(path: Path, need_gb: float) -> None:
    free = shutil.disk_usage(path).free / 1e9
    if free < need_gb:
        raise OSError(f"Espace insuffisant sur {path} : {free:.1f} Go libres, {need_gb} Go nécessaires")


def prepare(out_dir: Path, manifests: Path, work: Path, *, url: str = ZIP_URL, size: int = ZIP_BYTES,
            md5: str = ZIP_MD5, expected: dict = EXPECTED, deposit: Path | None = None, wait: float = 10,
            log=print) -> dict:
    """Enchaîne tout. Ne télécharge le ZIP que s'il manque quelque chose ; ne le supprime qu'après `final_check`."""
    index, receipts, zip_path = manifests / "siwis_neut_manifest.csv", manifests / "parts", work / "siwis.zip"
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rows = load_index(index)
    todo = rows is None or any(not part_is_valid(out_dir / n, receipts / f"{n}.json", g)
                               for n, g in parts_of(rows).items())
    if todo:
        require_space(out_dir, 1.5)
        require_space(work, 5.0)
        if deposit is not None and deposit.exists():
            log(f"ZIP déposé trouvé : {deposit} (aucun téléchargement)")
            import_zip(deposit, zip_path, size, md5)
        else:
            download_zip(zip_path, url, size, md5, wait=wait, log=log)
        log("ZIP vérifié (taille et MD5)")
        with zipfile.ZipFile(zip_path) as z:
            rows = rows or build_index(z, index, work, expected)
            parts = parts_of(rows)
            for i, (name, group) in enumerate(parts.items(), 1):
                write_part(z, group, out_dir / name, receipts / f"{name}.json", work)
                log(f"part {i}/{len(parts)} : {len(group)} segments")
    summary = final_check(rows, out_dir, receipts)
    _write_json(summary, manifests / "RESUME.json", work)
    zip_path.unlink(missing_ok=True)
    return summary
