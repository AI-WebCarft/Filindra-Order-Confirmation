"""Deux disponibilités distinctes : l'assistante répond à toute heure, les conseillers humains à heures fixes.

L'horaire ne sert qu'à informer le client. Aucune fonction de l'assistante n'en dépend.
"""

from __future__ import annotations

from datetime import datetime, timedelta

OPEN_HOUR, CLOSE_HOUR = 9, 19
OPEN_DAYS = range(0, 6)                       # lundi à samedi
DAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")

ADVISORS = "Nos conseillers humains sont disponibles du lundi au samedi, de 9 heures à 19 heures."
ASSISTANT = "Je suis disponible 24 heures sur 24 et 7 jours sur 7."


def advisors_open(now: datetime) -> bool:
    return now.weekday() in OPEN_DAYS and OPEN_HOUR <= now.hour < CLOSE_HOUR


def next_opening(now: datetime) -> str:
    """« aujourd'hui », « demain » ou le jour de la prochaine ouverture (jours fériés non connus)."""
    if now.weekday() in OPEN_DAYS and now.hour < OPEN_HOUR:
        return "aujourd'hui"
    day = now + timedelta(days=1)
    while day.weekday() not in OPEN_DAYS:
        day += timedelta(days=1)
    return "demain" if (day.date() - now.date()).days == 1 else DAYS[day.weekday()]


def advisors_now(now: datetime) -> str:
    """Horaires, puis la situation du moment. Ne dit jamais qu'un conseiller a été prévenu."""
    if advisors_open(now):
        return ADVISORS + " Nous sommes dans ces horaires."
    return f"{ADVISORS} Ils ne sont pas disponibles en ce moment et reprennent {next_opening(now)} à 9 heures."
