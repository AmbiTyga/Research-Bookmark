// Progress runs across the generation lane, back through scoring, then into the update.
export const stations = {
  state: [0, 0, 0], actor: [1, 0, 1], sample: [2, 0, 1],
  critic: [0, 1, 1], gae: [1, 1, 2], reward: [2, 1, 1],
  value: [0, 2, 1], policy: [2, 2, 1], step: [1, 2, 0],
}
export function positionFor(id) {
  const [column, lane, elevation] = stations[id]
  return {x: column * 320 + lane * 39, y: lane * 232 + column * 18 - elevation * 16}
}
export function tokenAt(frame, selected = 5) {
  if (frame < 16) return Math.floor(frame / 2)
  if (frame === 16) return 7
  return frame < 25 ? 24 - frame : selected
}
