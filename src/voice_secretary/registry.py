"""Registre des modèles interchangeables (§2.2).

Chaque modèle est désigné par un nom court (ex. "whisper-base") et une cible
"module:Classe" importée seulement à la création. Cela permet de :
- choisir les modèles depuis la configuration ou l'interface ;
- tester un modèle seul sans charger les bibliothèques lourdes des autres ;
- déclarer dès maintenant les modèles prévus aux étapes suivantes.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

from voice_secretary.nlu.base import NLUModel
from voice_secretary.stt.base import STTModel
from voice_secretary.tts.base import TTSModel

Kind = Literal["stt", "nlu", "tts"]

_BASE_CLASSES: dict[str, type] = {"stt": STTModel, "nlu": NLUModel, "tts": TTSModel}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: Kind
    target: str            # "paquet.module:Classe"
    family: Literal["pretrained", "scratch"]
    step: int              # étape du plan où l'implémentation est prévue
    description: str
    ram_gb: float = 0.5    # RAM réservée avant chargement (mesurée ou estimée, voir docs/RAPPORT_PC.md)


class ModelNotAvailableError(LookupError):
    """Modèle inconnu, ou déclaré mais pas encore implémenté."""


# Transcription : exactement DEUX modèles, un par famille (contribution « from scratch » et référence préentraînée).
# Modèles prévus par l'architecture (§2.6). Les implémentations arrivent aux étapes indiquées.
_SPECS: dict[tuple[str, str], ModelSpec] = {}


def _declare(spec: ModelSpec) -> None:
    _SPECS[(spec.kind, spec.name)] = spec


for _spec in (
    ModelSpec("whisper-base", "stt", "voice_secretary.stt.whisper_stt:WhisperSTT", "pretrained", 3,
              "openai/whisper-base – référence STT", 0.7),
    ModelSpec("stt-scratch", "stt", "voice_secretary.stt.scratch_guided:GuidedScratchSTT", "scratch", 7,
              "CNN + BiLSTM + CTC entraîné de zéro", 0.25),
    ModelSpec("qwen2.5-0.5b", "nlu", "voice_secretary.nlu.qwen_nlu:QwenNLU", "pretrained", 2,
              "Qwen/Qwen2.5-0.5B-Instruct – LLM génératif (sortie JSON)", 2.6),
    ModelSpec("nlu-scratch", "nlu", "voice_secretary.nlu.scratch_nlu:ScratchNLU", "scratch", 6,
              "Transformer encodeur : intention + slots (non génératif)", 0.15),
    ModelSpec("mms-tts-fra", "tts", "voice_secretary.tts.mms_tts:MMSTTS", "pretrained", 3,
              "facebook/mms-tts-fra (VITS, CC-BY-NC 4.0)", 0.5),
    ModelSpec("pocket-tts-estelle", "tts", "voice_secretary.tts.pocket_tts:PocketTTS", "pretrained", 3,
              "Kyutai Pocket TTS, voix Estelle (CC BY 4.0) – rendu « Proche et nette »", 1.0),
    ModelSpec("tts-scratch", "tts", "voice_secretary.tts.scratch_tts:ScratchTTS", "scratch", 8,
              "VITS réduit entraîné de zéro sur SIWIS (ou repli, §2.8)", 0.5),
):
    _declare(_spec)


def register(spec: ModelSpec) -> None:
    """Ajoute ou remplace un modèle (utile pour les tests et les expériences)."""
    if spec.kind not in _BASE_CLASSES:
        raise ValueError(f"Type de modèle inconnu : {spec.kind!r}")
    _declare(spec)


def get_spec(kind: Kind, name: str) -> ModelSpec:
    try:
        return _SPECS[(kind, name)]
    except KeyError:
        known = sorted(n for k, n in _SPECS if k == kind)
        raise ModelNotAvailableError(
            f"Modèle {kind} inconnu : {name!r}. Modèles déclarés : {known}"
        ) from None


def list_models(kind: Kind | None = None) -> list[ModelSpec]:
    return sorted(
        (s for s in _SPECS.values() if kind is None or s.kind == kind),
        key=lambda s: (s.kind, s.step, s.name),
    )


def _load_class(spec: ModelSpec) -> type:
    module_name, _, class_name = spec.target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # Seul le module cible manquant signifie "pas encore implémenté" ;
        # une dépendance manquante à l'intérieur du module est une vraie erreur.
        if exc.name == module_name:
            raise ModelNotAvailableError(
                f"Le modèle {spec.name!r} est prévu à l'étape {spec.step} et n'est pas encore implémenté."
            ) from None
        raise
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ModelNotAvailableError(f"Classe {class_name!r} absente de {module_name!r}.")
    base = _BASE_CLASSES[spec.kind]
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise TypeError(f"{spec.target} doit hériter de {base.__name__}.")
    return cls


def create(kind: Kind, name: str, **kwargs: Any) -> STTModel | NLUModel | TTSModel:
    """Instancie le modèle `name` du type `kind`. Le nom est transmis au constructeur."""
    spec = get_spec(kind, name)
    cls = _load_class(spec)
    try:
        return cls(model_name=spec.name, **kwargs)
    except FileNotFoundError as exc:
        # modèle implémenté mais pas encore entraîné (checkpoint absent)
        raise ModelNotAvailableError(f"Le modèle {spec.name!r} n'est pas encore entraîné : {exc}") from None


def is_available(kind: Kind, name: str) -> bool:
    """Vrai si le modèle est déclaré, implémenté et prêt (checkpoint présent), sans l'instancier."""
    try:
        cls = _load_class(get_spec(kind, name))
    except ModelNotAvailableError:
        return False
    is_ready = getattr(cls, "is_ready", None)
    return bool(is_ready()) if callable(is_ready) else True
