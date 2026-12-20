"""Décodage du STT « from scratch » : mêmes poids, même réseau, meilleure lecture de ses sorties CTC.

- Décodage en faisceau avec un petit modèle de langue de caractères, appris à partir des phrases d'ENTRAÎNEMENT du projet.
- Décodage guidé par la question posée (numéro, code postal, nom) : le modèle de langue connaît la FORME de la réponse,
  jamais la réponse attendue. Les numéros sont tirés au hasard ; les noms sont tous ceux de la boutique, prénoms et noms
  mélangés, quel que soit le client ou la commande.
- Une réponse guidée n'est gardée que si le son la soutient presque aussi bien que la lecture libre ; sinon c'est la
  lecture libre qui est rendue. Une lecture que le son ne soutient pas du tout est refusée (texte vide) : on fait répéter.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from voice_secretary.stt.scratch_model import ALPHABET, targets_to_text, text_to_targets
from voice_secretary.text.spoken import cardinal

V = len(ALPHABET) + 1            # 0 = blanc CTC ; réutilisé par les modèles de langue pour « fin de phrase »
SPACE = ALPHABET.index(" ") + 1
NEG = -1e9


def _add(a: float, b: float) -> float:
    """log(exp(a) + exp(b)), plus rapide que NumPy sur deux nombres."""
    if a < b:
        a, b = b, a
    return a if b - a < -40 else a + math.log1p(math.exp(b - a))


class CharLM:
    """n-grammes de caractères, lissage de Witten-Bell (chaque ordre complète le précédent)."""

    def __init__(self, sentences: list[str], order: int) -> None:
        self.order = order
        counts: dict[tuple, dict[int, int]] = defaultdict(dict)
        for sentence in sentences:
            ids = [0] * (order - 1) + text_to_targets(sentence) + [0]
            for i in range(order - 1, len(ids)):
                c = ids[i]
                for n in range(order):
                    d = counts[tuple(ids[i - n:i])]
                    d[c] = d.get(c, 0) + 1
        self._counts = dict(counts)
        self._cache: dict[tuple, np.ndarray] = {}

    @property
    def start(self) -> tuple:
        return (0,) * (self.order - 1)

    def step(self, state: tuple, symbol: int) -> tuple:
        return (*state[1:], symbol) if state else ()

    def log_probs(self, context: tuple) -> np.ndarray:
        """log P(symbole | contexte) pour tous les symboles ; l'indice 0 est la fin de phrase."""
        cached = self._cache.get(context)
        if cached is None:
            p = np.full(V, 1 / V)
            for n in range(len(context) + 1):
                d = self._counts.get(context[len(context) - n:])
                if d is None:
                    break
                total, kinds = sum(d.values()), len(d)
                p = p * (kinds / (total + kinds))
                for c, k in d.items():
                    p[c] += k / (total + kinds)
            cached = self._cache[context] = np.log(p)
            if len(self._cache) > 20000:
                self._cache.clear()
        return cached


class Grammar:
    """Formes de réponse autorisées (toutes au même poids), compilées en automate de caractères.

    `best` cherche la lecture la plus vraisemblable parmi TOUTES celles que la grammaire admet (Viterbi exact, sans élagage).
    """

    def __init__(self, shape) -> None:
        self._count, self._arcs, self._free = 0, [], []        # arcs (départ, symbole, arrivée) ; passages libres
        first, end = self._node(), self._node()
        self._build(shape, first, end)
        src, sym, dst = (np.array(c) for c in zip(*self._arcs))
        self._src, self._sym, self._dst, self._first = src, sym, dst, first
        self._levels = self._order_free()
        closing = np.full(self._count, NEG)                    # nœuds d'où la fin est atteinte sans rien prononcer
        closing[end] = 0.0
        for x, y in reversed(self._levels):
            np.maximum.at(closing, x, closing[y])
        before_last_space = np.zeros(self._count, bool)        # l'espace qui suit le dernier mot n'est pas prononcé
        before_last_space[src[(sym == SPACE) & (closing[dst] == 0)]] = True
        self._final = (closing[dst] == 0) | before_last_space[dst]
        many = np.bincount(dst, minlength=self._count)[dst] > 1
        self._alone, self._shared = np.flatnonzero(~many), np.flatnonzero(many)
        into = {d: i for i, d in enumerate(dst.tolist())}
        self._double = np.full(len(src), -1)                   # lettre doublée : un blanc est obligatoire entre les deux
        for i, (start, symbol) in enumerate(zip(src.tolist(), sym.tolist())):
            j = into.get(start, -1)
            if j >= 0 and sym[j] == symbol:
                self._double[i] = j

    def _node(self) -> int:
        self._count += 1
        return self._count - 1

    def _build(self, shape, a: int, b: int) -> None:
        """Texte : mots exacts ; tuple : suite (espaces ajoutés) ; liste : au choix ; None : rien."""
        if shape is None:
            self._free.append((a, b))
        elif isinstance(shape, str):
            ids = text_to_targets(shape)
            for symbol in ids:
                n = self._node()
                self._arcs.append((a, symbol, n))
                a = n
            self._arcs.append((a, SPACE, b))
        elif isinstance(shape, tuple):
            for part in shape[:-1]:
                n = self._node()
                self._build(part, a, n)
                a = n
            self._build(shape[-1], a, b)
        else:
            for option in shape:
                self._build(option, a, b)

    def _order_free(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Passages libres rangés par niveaux : un niveau ne dépend que des précédents."""
        depth: dict[int, int] = {}
        for _ in range(len(self._free) + 1):
            changed = False
            for x, y in self._free:
                d = depth.get(x, 0) + 1
                if d > depth.get(y, 0):
                    depth[y], changed = d, True
            if not changed:
                break
        levels: dict[int, list] = defaultdict(list)
        for x, y in self._free:
            levels[depth.get(x, 0)].append((x, y))
        return [tuple(np.array(c) for c in zip(*levels[k])) for k in sorted(levels)]

    def best(self, lp: np.ndarray) -> list[int]:
        """Meilleure lecture admise par la grammaire ; liste vide si le son est trop court pour aucune d'elles."""
        src, sym, dst, rows = self._src, self._sym, self._dst, np.arange(len(self._src))
        doubled = np.flatnonzero(self._double >= 0)
        voiced, blank = np.full(len(src), NEG), np.full(len(src), NEG)     # caractère tenu, ou suivi de blancs
        idle, history = 0.0, []                                            # idle : rien n'a encore été dit
        for frame in lp:
            ended, in_blank = np.maximum(voiced, blank), blank > voiced
            node, who = np.full(self._count, NEG), np.full(self._count, -1)
            node[dst[self._alone]], who[dst[self._alone]] = ended[self._alone], self._alone
            order = self._shared[np.argsort(ended[self._shared], kind="stable")]       # le meilleur est écrit en dernier
            node[dst[order]], who[dst[order]] = ended[order], order
            node[self._first], who[self._first] = idle, -1
            for x, y in self._levels:
                order = np.argsort(node[x], kind="stable")
                x, y = x[order], y[order]
                better = node[x] > node[y]
                node[y[better]], who[y[better]] = node[x[better]], who[x[better]]
            enter, origin = node[src], who[src]
            from_blank = in_blank[origin]
            enter[doubled], origin[doubled], from_blank[doubled] = blank[self._double[doubled]], self._double[doubled], True
            stay = voiced >= enter
            history.append((np.where(stay, rows, origin), stay, from_blank, voiced > blank))
            voiced, blank = np.where(stay, voiced, enter) + frame[sym], ended + frame[0]
            idle += float(frame[0])
        score = np.where(self._final, np.maximum(voiced, blank), NEG)
        arc = int(score.argmax())
        if score[arc] <= NEG / 2:
            return []
        out, silent = [], bool(blank[arc] > voiced[arc])
        for before, stay, from_blank, blank_from_voiced in reversed(history):
            if silent:
                silent = not blank_from_voiced[arc]
            elif not stay[arc]:
                out.append(int(sym[arc]))
                if before[arc] < 0:
                    break
                silent, arc = bool(from_blank[arc]), int(before[arc])
        return out[::-1]


def beam_search(lp: np.ndarray, lm: CharLM, alpha: float, beta: float, width: int = 12, floor: float = -7.0) -> list[list[int]]:
    """Faisceau de préfixes CTC, meilleures lectures d'abord. Score : son + alpha × langue + beta par caractère."""
    beams = {(): (0.0, NEG, 0.0, lm.start)}                         # préfixe → (fin blanc, fin non blanc, langue, état)
    for frame in lp.tolist():
        symbols = [s for s in range(1, V) if frame[s] > floor]
        blank = frame[0]
        new: dict[tuple, list] = {}
        for prefix, (pb, pnb, ls, state) in beams.items():
            total = _add(pb, pnb)
            e = new.get(prefix)
            if e is None:
                e = new[prefix] = [NEG, NEG, ls, state]
            e[0] = _add(e[0], total + blank)
            last = prefix[-1] if prefix else 0
            if last:
                e[1] = _add(e[1], pnb + frame[last])
            if not symbols:
                continue
            langue = lm.log_probs(state)
            for s in symbols:
                if s == SPACE and (not prefix or last == SPACE):
                    continue
                key = (*prefix, s)
                q = new.get(key)
                if q is None:
                    q = new[key] = [NEG, NEG, ls + alpha * float(langue[s]) + beta, lm.step(state, s)]
                q[1] = _add(q[1], (pb if s == last else total) + frame[s])
        best = sorted(new.items(), key=lambda kv: -(_add(kv[1][0], kv[1][1]) + kv[1][2]))[:width]
        beams = {p: tuple(v) for p, v in best}
    ends = [(_add(pb, pnb) + ls + alpha * float(lm.log_probs(state)[0]), list(prefix))
            for prefix, (pb, pnb, ls, state) in beams.items()]
    return [prefix for _, prefix in sorted(ends, key=lambda x: -x[0])]


def acoustic_score(lp: np.ndarray, ids: list[int]) -> float:
    """log P(texte | son) exact (algorithme avant de la CTC), sans modèle de langue."""
    import torch

    if not ids:
        return float(lp[:, 0].sum())
    loss = torch.nn.functional.ctc_loss(torch.from_numpy(lp)[:, None], torch.tensor([ids]), torch.tensor([len(lp)]),
                                        torch.tensor([len(ids)]), reduction="sum")
    return -float(loss) if math.isfinite(float(loss)) else NEG


def greedy(lp: np.ndarray) -> list[int]:
    out, prev = [], 0
    for s in lp.argmax(1).tolist():
        if s and s != prev:
            out.append(s)
        prev = s
    return out


# ---------------------------------------------------------------------- formes de réponse
_ORDER = [None, "la", "c'est la", "c'est", "la commande", "c'est la commande", "commande", "numéro", "le numéro", "commande numéro",
          "le numéro est", "le numéro c'est", "ma commande c'est la", "ma commande est la", "la commande numéro", "mon numéro est", "mon numéro c'est",
          *(f"{start}numéro de commande{end}" for start in ("", "le ", "mon ", "et le ", "et mon ") for end in ("", " est", " c'est"))]
_POSTAL = [None, "le", "c'est", "c'est le", "code postal", "mon code postal est", "le code postal est", "mon code postal",
           "mon code postal c'est", "le code postal c'est", "le code c'est", "et le code postal c'est", "et le code postal est",
           "et le code postal", "et mon code postal", "et mon code postal est", "et mon code postal c'est"]
_NAME = [None, "je m'appelle", "je suis", "mon nom est", "au nom de", "c'est", "c'est au nom de", "mon nom c'est", "nom",
         "alors je m'appelle", "bonjour je m'appelle", "oui je m'appelle", "et je m'appelle", "non je m'appelle", "non c'est", "le nom est", "le nom c'est"]
_DIGIT = [cardinal(str(d)) for d in range(10)]
_SUB100 = [cardinal(str(n)) for n in range(1, 100)] + ["quatre vingt"]
_HUNDREDS = ["cent"] + [(d, ["cent", "cents"]) for d in _DIGIT[2:]]
_SUB1000 = [None, *_SUB100, *((h, [None, *_SUB100]) for h in _HUNDREDS)]
#: 1000 à 9999, et cinq chiffres jusqu'à 98999 : dits en nombre ou chiffre par chiffre. Aucun numéro n'est privilégié.
ORDER_NUMBER = [("mille", _SUB1000[1:]), (_DIGIT[2:], "mille", _SUB1000), (_DIGIT[1:], _DIGIT, _DIGIT, _DIGIT)]
POSTAL_CODE = [([cardinal(str(n)) for n in range(10, 99)], "mille", _SUB1000), (_DIGIT, _DIGIT, _DIGIT, _DIGIT, _DIGIT)]


def answer_shape(expected: tuple[str, ...], first: list[str], last: list[str]) -> list:
    """Une seule des informations demandées, ou plusieurs dans l'ordre. Noms : tout prénom avec tout nom."""
    parts = {"numero_commande": (_ORDER, ORDER_NUMBER), "code_postal": (_POSTAL, POSTAL_CODE)}
    if first and last:
        parts["nom"] = (_NAME, list(first), list(last))
    known = [parts[f] for f in ("numero_commande", "nom", "code_postal") if f in expected and f in parts]
    shapes = list(known)
    if len(known) == 2:
        shapes.append(tuple(known))
    if len(known) == 3:
        shapes += [tuple(known), tuple(known[:2]), tuple(known[1:]), (known[0], known[2])]
    return shapes


@dataclass(frozen=True)
class Tuning:
    """Réglé sur evaluation/stt_synthetique (jeu « reglage ») ; jamais sur le jeu d'évaluation."""

    alpha: float = 0.8
    beta: float = 1.8
    width: int = 12
    max_gap: float = 1.2             # perte de vraisemblance sonore admise par caractère, par rapport à la lecture libre
    min_confidence: float = 0.2      # en dessous : lecture refusée
    min_short: float = 0.35          # plus strict pour un ou deux mots (« oui », « non ») : un bruit ne doit pas répondre


@dataclass(frozen=True)
class Reading:
    text: str
    confidence: float                # 0 à 1
    guided: bool = False
    rejected: bool = False


class Decoder:
    def __init__(self, corpus: Path, tuning: Tuning = Tuning()) -> None:
        self.tuning = tuning
        lines = [json.loads(line)["text"] for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.general = CharLM(lines, 6)
        self._names: tuple[list[str], list[str]] = ([], [])
        self._grammars: dict[tuple[str, ...], Grammar | None] = {}

    def use_names(self, first: Iterable[str], last: Iterable[str]) -> None:
        names = sorted(set(first)), sorted(set(last))
        if names != self._names:
            self._names, self._grammars = names, {}

    def grammar(self, expected: tuple[str, ...]) -> Grammar | None:
        if expected not in self._grammars:
            if len(self._grammars) >= 3:                       # la plus grande pèse quelques Mo
                self._grammars.clear()
            shape = answer_shape(expected, *self._names)
            self._grammars[expected] = Grammar(shape) if shape else None
        return self._grammars[expected]

    @staticmethod
    def confidence(lp: np.ndarray, ids: list[int]) -> float:
        """Netteté du son pour le réseau, réduite si le texte s'éloigne de la lecture la plus vraisemblable."""
        voiced = lp.argmax(1) != 0
        sharp = float(np.exp(lp.max(1)[voiced].mean())) if voiced.any() else 0.0
        gap = max(0.0, acoustic_score(lp, greedy(lp)) - acoustic_score(lp, ids)) / max(len(ids), 1)
        return sharp * math.exp(-gap)

    def read(self, lp: np.ndarray, expected: Iterable[str] = ()) -> Reading:
        """`lp` : log-probabilités (trames, symboles). `expected` : informations que l'assistante vient de demander."""
        t = self.tuning
        free = next(iter(beam_search(lp, self.general, t.alpha, t.beta, t.width)), [])
        chosen, guided = free, False
        expected = tuple(f for f in ("numero_commande", "nom", "code_postal") if f in set(expected))
        grammar = self.grammar(expected) if expected else None
        if grammar is not None:
            ids = grammar.best(lp)
            if ids and (acoustic_score(lp, free) - acoustic_score(lp, ids)) / len(ids) <= t.max_gap:
                chosen, guided = ids, True
        confidence = self.confidence(lp, chosen)
        text = " ".join(targets_to_text(chosen).split())
        rejected = not text or confidence < (t.min_short if len(text.split()) <= 2 and not guided else t.min_confidence)
        return Reading("" if rejected else text, confidence, guided, rejected)
