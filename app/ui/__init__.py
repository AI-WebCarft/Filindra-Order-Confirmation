"""Interface Gradio : rendu HTML, thème et script de l'orbe (aucune logique métier)."""

from pathlib import Path

UI_DIR = Path(__file__).resolve().parent

ORB_HTML = """
<div class="vs-orb-wrap">
  <div id="vs-orb" class="vs-orb" data-state="idle" role="img" aria-label="Assistante vocale">
    <div class="vs-orb-scale">
      <div class="vs-orb-glow"></div>
      <div class="vs-orb-ball">
        <div class="vs-rotor">
          <div class="vs-core-orange"></div>
          <div class="vs-core-cream"></div>
        </div>
        <div class="vs-rim"></div>
        <div class="vs-streak"></div>
        <div class="vs-boost"></div>
        <div class="vs-think"></div>
        <div class="vs-feather"></div>
      </div>
      <div class="vs-alert"></div>
    </div>
  </div>
</div>
<div id="vs-orb-caption" class="vs-orb-caption"></div>
"""

LIVE_HTML = ('<div id="vs-live" class="vs-live"><span class="vs-live-dot"></span>'
             '<span class="vs-live-text">Hors ligne</span></div>')


def read(name: str) -> str:
    return (UI_DIR / name).read_text(encoding="utf-8")
