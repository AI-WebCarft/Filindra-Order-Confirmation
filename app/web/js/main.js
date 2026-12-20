/* Point d'entrée : relie le moteur à l'interface. */
import { createEngine } from "./engine.js";
import { createMic, createPlayer } from "./sound.js";
import { startUI } from "./ui.js";

// Police chargée sans bloquer l'affichage ; hors ligne, Segoe UI prend le relais.
const font = document.createElement("link");
font.rel = "stylesheet";
font.href = "https://fonts.googleapis.com/css2?family=Inter:wght@400..700&display=swap";
document.head.append(font);

startUI(createEngine({ mic: createMic(), player: createPlayer() }));
