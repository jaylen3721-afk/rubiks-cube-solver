# Rubik's Cube Solver

Deterministic Kociemba two-phase solver, written for the make.fun bounty
"Build the best Rubik's Cube solver".

- Pure TypeScript, no dependencies, no network.
- Reads each instance (`cube.txt`, one 54-letter facelet string in Kociemba
  order) from `$MAKEFUN_INPUT_DIR` and writes one move string per instance
  to stdout and to `$MAKEFUN_OUTPUT_DIR/solution.txt`.
- Pruning tables are generated at startup, so the repository stays small.
- The search is bounded by node counts, never by wall-clock time, so two
  runs on the same input produce identical output.
- Each cube is tried in six orientations and with single premoves; the
  shortest verified solution wins.
