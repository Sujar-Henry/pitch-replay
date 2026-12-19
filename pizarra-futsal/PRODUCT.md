# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The primary user is a futsal coach explaining plays to their own team. They use the board at four moments:

- **Pre-match talk:** explaining the game plan or a play to the squad, in the dressing room or on the court.
- **Time-out or bench:** correcting something in a few seconds during a match. They are standing, in a hurry, often using one hand, with noise around them and sometimes in sunlight.
- **Training:** setting up and explaining a drill or a set piece before the team practises it.
- **Player review:** players study plays on their own phones. They review only the plays that ship with the app (see Capabilities and Constraints).

## Product Purpose

The board makes a play visible faster than words can describe it. The coach places two teams of five and a ball on a to-scale futsal court, moves them, and draws the runs and passes. Success means a coach can show a correction inside a time-out, and players can see who moves where and when.

## Positioning

Four things are non-negotiable, and every new feature must keep them true:

- **No account, no server, no connection.** The board opens and works on the court straight away.
- **Built for futsal.** It uses a 40×20 m court to scale, five against five with goalkeepers, and the systems and vocabulary of futsal rather than eleven-a-side football.
- **Fast with one hand.** Placing, drawing and undoing take seconds, standing up and in a hurry.
- **Accessible and legible.** It reads in sunlight and works with a screen reader or a keyboard.

## Operating Context

- **Device:** mostly a phone held in portrait. Turning it lays the court on its side.
- **Installation:** a web app installed from GitHub Pages: in Chrome on Android, or through Safari's Add to Home Screen on iPhone.
- **Where it is used:** indoor sports halls and outdoor courts. The light may be harsh, the bench is noisy, and there may be no signal.
- **Where it lives:**
  - The board sits in `pizarra-futsal/` inside pitch-replay, an unrelated Python project owned by someone else.
  - It is published from the fork davidop/pitch-replay at <https://davidop.github.io/pitch-replay/> and proposed upstream in Sujar-Henry/pitch-replay#6.

## Capabilities and Constraints

### Built

- Two teams of five (orange circles and white squares), each with a goalkeeper, plus a ball. They move by dragging (with several fingers at once), by tapping a token and then a spot, or with the keyboard.
- Diamond (rombo) and square (cuadrado) formations for both teams.
- Drawing mode for arrows.
- An undo that covers moves, formations, numbers and drawings.
- A long-press that changes a player's shirt number.
- Plays saved by name on the device.
- Eight ready-made animated plays, two per family: set pieces, positional attack, breaking the press, and defending. Each step has one sentence of at most 90 characters, written in Spanish and English.
  - Navigation goes step by step (Siguiente, Anterior) or runs straight through (Reproducir).
  - Tokens are locked while a play is shown. "Usar en la pizarra" moves the current step onto the board; "Salir" restores the board as it was.
  - Overlapping tokens are pushed apart on screen according to their drawn size. The ball holds its place only for whoever has it, and our team holds its place against the rival.
- Landscape layout and offline use.
- Installation: an in-app "Instalar" offer on Android, and Share-gesture instructions on iPhone.

### Technical constraints

- **Code:** static HTML, CSS and JavaScript in a single `index.html`, with no build step, no dependencies and no CDN. Every file stays inside `pizarra-futsal/`.
- **Offline cache:** a service worker with a versioned cache. Bump `CACHE` in `sw.js` on every change, or installed copies keep the old version.
- **Storage:** saved plays live in `localStorage` on the device where they were made. On iPhone, Safari and the installed app keep separate storage, and vibration is unavailable.
- **Bundled assets:** they need clear redistribution rights. The shirt-number typeface is under the SIL Open Font License (`fonts/OFL.txt`).

### Decided, not built yet

- **Spanish and English interface.** Every label is still in Spanish. Only the ready-made plays already carry both languages.

### Open decisions

- How the language is chosen.
- **The coach must review the eight drafted plays** (positions and sentences) before they are treated as final.
- Whether coaches can create animated plays themselves.

### Not planned

- Sending a coach's own saved plays to other devices. Players get only the preloaded plays.

## Brand Commitments

- **Name:** "Pizarra Fútbol Sala", shortened to "Pizarra" under the home-screen icon.
- **Voice:** a coach's plain, direct language. Buttons and messages say what happens, with the same words throughout the flow: "Cambiar dorsal", "Guardar jugada", "Cargar". Spanish copy uses the vocabulary of Spain.

## Evidence on Hand

- A screenshot of the board with a drawn play: `docs/images/pizarra-futsal.png`, at the repository root.
- There are no users, testimonials, usage data or reviews yet. Do not invent any.

## Product Principles

1. **The court comes first.** Every second spent on the interface is a second not spent explaining the play.
2. **It works with nothing.** No account, network or setup is needed, for every feature, including future ones.
3. **Futsal truth.** Distances, systems, set pieces and words must be ones a futsal coach recognises. Formations and preloaded plays are drawn to scale.
4. **Usable by everyone, anywhere.** It must be legible in sunlight and usable with one hand, a screen reader or a keyboard.

## Accessibility & Inclusion

- **Standard:** WCAG 2.1 AA is required.
- **Targets and contrast:** touch targets are at least 44×44 px. Text contrast is at least 4.5:1, and non-text contrast is at least 3:1.
- **Teams:** the two teams differ by shape as well as colour.
- **Alternative input:**
  - Every token can be moved without dragging (tap, then tap a spot) and from the keyboard.
  - Moves and changes are announced to screen readers.
- **Layout:** it holds at 200% zoom, and words in buttons are never split.
- **Motion:** respect `prefers-reduced-motion`. This matters for the animated plays, which must still be followable step by step without continuous motion.
