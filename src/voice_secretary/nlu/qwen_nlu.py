"""Compréhension par LLM génératif pré-entraîné : Qwen/Qwen2.5-0.5B-Instruct (§2.6, §2.7).

Le modèle produit un JSON (intention + slots) validé par `nlu/schema.py`. Il ne voit jamais
la base de commandes et ne peut rien exécuter. En configuration A2, le même modèle peut
aussi reformuler la réponse de référence (`generate_reply`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from voice_secretary.config import PROJECT_ROOT
from voice_secretary.dialogue.prompts import (
    NLU_SYSTEM_PROMPT,
    REPLY_SYSTEM_PROMPT,
    fewshot_messages,
    nlu_user_message,
    reply_user_message,
)
from voice_secretary.nlu.base import NLUModel, NLUResult
from voice_secretary.nlu.schema import parse_model_output

if TYPE_CHECKING:
    from voice_secretary.dialogue.state import DialogueState

DEFAULT_HF_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_FEWSHOT = PROJECT_ROOT / "data" / "nlu" / "fewshot_qwen.jsonl"


def load_fewshot(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dialogue_context(state: "DialogueState") -> str:
    """Contexte minimal transmis au modèle : action en attente et dernière question de l'assistante."""
    if state.pending_action is not None:
        # Indication courte et explicite : la longue phrase de reformulation (montants, numéros)
        # poussait le petit modèle à recopier des valeurs au lieu de reconnaître « oui » / « non ».
        return ("Une action attend la confirmation du client : s'il accepte, l'intention est affirmer ; "
                "s'il refuse, nier.")
    last = next((t.text for t in reversed(state.history) if t.role == "assistant"), "")
    return f"Dernière phrase de l'assistante : « {last[:200]} »" if last else ""


class QwenNLU(NLUModel):
    name = "qwen2.5-0.5b"

    def __init__(self, model_name: str | None = None, hf_id: str = DEFAULT_HF_ID,
                 fewshot_path: str | Path = DEFAULT_FEWSHOT, device: str = "cpu",
                 max_new_tokens: int = 96) -> None:
        super().__init__(model_name)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.hf_id = hf_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device).eval()
        # Remarque : la quantification int8 dynamique a été testée (tools/bench_qwen_cpu.py) et écartée :
        # le modèle 0,5B ne produit alors plus de JSON valide. On reste en float32 (~2,4 Go de RAM).
        self.fewshot = fewshot_messages(load_fewshot(fewshot_path))
        self._nlu_prefix = [{"role": "system", "content": NLU_SYSTEM_PROMPT}, *self.fewshot]
        self._prefix_ids, self._prefix_cache = self._build_prefix_cache(self._nlu_prefix)

    def _encode(self, messages: list[dict], generation_prompt: bool):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=generation_prompt)
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def _build_prefix_cache(self, prefix_messages: list[dict]):
        """Calcule une seule fois le cache clés/valeurs du préfixe fixe (consigne + exemples).

        Sur CPU, c'est l'essentiel du temps de calcul : chaque tour ne traite ensuite que
        le message du client. Le résultat est identique (décodage glouton, même préfixe).
        """
        from transformers import DynamicCache

        ids = self._encode(prefix_messages, generation_prompt=False)["input_ids"]
        cache = DynamicCache()
        with self._torch.inference_mode():
            self.model(input_ids=ids, cache=cache, use_cache=True)
        return ids, cache

    def _generate(self, messages: list[dict], max_new_tokens: int, use_prefix: bool = False) -> str:
        import copy

        inputs = self._encode(messages, generation_prompt=True)
        ids = inputs["input_ids"]
        kwargs = {}
        n_prefix = self._prefix_ids.shape[1]
        if use_prefix and ids.shape[1] > n_prefix and self._torch.equal(ids[:, :n_prefix], self._prefix_ids):
            kwargs["cache"] = copy.deepcopy(self._prefix_cache)   # le cache est modifié en place
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id, **kwargs,
            )
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def understand(self, text: str, state: "DialogueState") -> NLUResult:
        messages = [*self._nlu_prefix,
                    {"role": "user", "content": nlu_user_message(text, dialogue_context(state))}]
        raw = self._generate(messages, self.max_new_tokens, use_prefix=True)
        return parse_model_output(raw, text, self.name)   # lève NLUFormatError si inexploitable

    def generate_reply(self, client_text: str, reference_reply: str) -> str:
        """Configuration A2 : reformulation libre de la réponse de référence (étudiée à part, §2.7)."""
        messages = [{"role": "system", "content": REPLY_SYSTEM_PROMPT},
                    {"role": "user", "content": reply_user_message(client_text, reference_reply)}]
        return self._generate(messages, 120)
