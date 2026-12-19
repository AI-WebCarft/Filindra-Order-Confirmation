/* Point d'entrée : relie le moteur à l'interface. */
import { createEngine } from "./engine.js";
import { createMic, createPlayer } from "./sound.js";
import { startUI } from "./ui.js";

startUI(createEngine({ mic: createMic(), player: createPlayer() }));
