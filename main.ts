// Rubik's Cube solver for the make.fun bounty "Build the best Rubik's Cube solver".
// Pure TypeScript, no dependencies, no network. Deterministic: the search is
// bounded by node counts, never by wall-clock time, so two runs on the same
// input produce the same bytes.
//
// Method: Kociemba two-phase search, implemented from the published
// algorithm description. Pruning tables are generated at startup (a few
// seconds) so the repository stays far below the 1 MiB limit. The solver
// tries the cube in six orientations and with single premoves, and keeps the
// shortest solution it finds inside a fixed node budget.
//
// Input:  the grader places the drawn instances read-only at
//   $MAKEFUN_INPUT_DIR (default /input). Each instance is a cube.txt holding
//   one 54-letter facelet string (Kociemba order, faces U, R, F, D, L, B).
//   The program also accepts a single file with one 54-letter string per
//   line.
// Output: one move string per instance, space separated (U, U2, U' ...),
//   written to stdout (one line per instance, in input order) and to
//   $MAKEFUN_OUTPUT_DIR/solution.txt (default /output/solution.txt).
//   A move string is scored against par = scramble length - 2, so shorter
//   is better; the half-turn metric counts U, U2 and U' as one move each.

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------------------
// Moves. 18 moves, index = face * 3 + power.
// Faces: 0=U, 1=D, 2=R, 3=L, 4=F, 5=B. Powers: 0=clockwise, 1=double, 2=counter.
// ---------------------------------------------------------------------------
const MOVE_NAMES = [
  "U", "U2", "U'",
  "D", "D2", "D'",
  "R", "R2", "R'",
  "L", "L2", "L'",
  "F", "F2", "F'",
  "B", "B2", "B'",
];
const FACE_OF_MOVE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];
// Phase 2 may only use U/D quarter turns and half turns of R/L/F/B.
const PHASE2_MOVES = [0, 1, 2, 3, 4, 5, 7, 10, 13, 16];
// Opposite face pairs: U<->D, R<->L, F<->B.
const OPPOSITE_FACE = [1, 0, 3, 2, 5, 4];

// ---------------------------------------------------------------------------
// Cubie representation. Corners: URF=0, UFL=1, ULB=2, UBR=3, DFR=4, DLF=5,
// DBL=6, DRB=7. Edges: UR=0, UF=1, UL=2, UB=3, DR=4, DF=5, DL=6, DB=7,
// FR=8, FL=9, BL=10, BR=11. Colours: U=0, R=1, F=2, D=3, L=4, B=5.
// ---------------------------------------------------------------------------
interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

// Quarter-turn moves, in Kociemba's published tables (cp, co, ep, eo).
// Each entry lists, for every position, which cubie moves there and how its
// orientation changes.
const BASE_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASE_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const BASE_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASE_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// The six quarter-turn moves as cubies, in face order U, D, R, L, F, B.
const BASE_MOVES: Cubie[] = [0, 1, 2, 3, 4, 5].map((f) => ({
  cp: BASE_CP[f].slice(),
  co: BASE_CO[f].slice(),
  ep: BASE_EP[f].slice(),
  eo: BASE_EO[f].slice(),
}));

function identityCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

// Kociemba's multiply: result = a * b (apply a, then b).
function multiplyCubie(a: Cubie, b: Cubie): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// All 18 moves, built by composing quarter turns.
const MOVES: Cubie[] = (() => {
  const out: Cubie[] = [];
  for (let f = 0; f < 6; f++) {
    const q = BASE_MOVES[f];
    const d = multiplyCubie(q, q);
    const t = multiplyCubie(d, q);
    out.push(q, d, t);
  }
  return out;
})();

function applyMove(c: Cubie, m: number): Cubie {
  return multiplyCubie(c, MOVES[m]);
}

// ---------------------------------------------------------------------------
// Facelet <-> cubie conversion. Facelet order: U1..U9, R1..R9, F1..F9,
// D1..D9, L1..L9, B1..B9 (indices 0..53). Colour letters: U,R,F,D,L,B.
// ---------------------------------------------------------------------------
const CORNER_FACELET = [
  [8, 9, 20], // URF
  [6, 18, 38], // UFL
  [0, 36, 47], // ULB
  [2, 45, 11], // UBR
  [29, 26, 15], // DFR
  [27, 44, 24], // DLF
  [33, 53, 42], // DBL
  [35, 17, 51], // DRB
];
const EDGE_FACELET = [
  [5, 10], // UR
  [7, 19], // UF
  [3, 37], // UL
  [1, 46], // UB
  [32, 16], // DR
  [28, 25], // DF
  [30, 43], // DL
  [34, 52], // DB
  [23, 12], // FR
  [21, 41], // FL
  [50, 39], // BL
  [48, 14], // BR
];
const CORNER_COLOR = [
  [0, 1, 2], // URF
  [0, 2, 4], // UFL
  [0, 4, 5], // ULB
  [0, 5, 1], // UBR
  [3, 2, 1], // DFR
  [3, 4, 2], // DLF
  [3, 5, 4], // DBL
  [3, 1, 5], // DRB
];
const EDGE_COLOR = [
  [0, 1], // UR
  [0, 2], // UF
  [0, 4], // UL
  [0, 5], // UB
  [3, 1], // DR
  [3, 2], // DF
  [3, 4], // DL
  [3, 5], // DB
  [2, 1], // FR
  [2, 4], // FL
  [5, 4], // BL
  [5, 1], // BR
];
const FACELET_COLOR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 } as const;
const COLOR_LETTER = ["U", "R", "F", "D", "L", "B"];

function faceletToCubie(facelets: string): Cubie {
  const f: number[] = new Array<number>(54);
  for (let i = 0; i < 54; i++) {
    f[i] = FACELET_COLOR[facelets[i] as keyof typeof FACELET_COLOR];
  }
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const cols = [f[CORNER_FACELET[i][0]], f[CORNER_FACELET[i][1]], f[CORNER_FACELET[i][2]]];
    let ori = 0;
    for (let j = 0; j < 3; j++) {
      if (cols[j] === 0 || cols[j] === 3) {
        ori = j;
        break;
      }
    }
    co[i] = ori;
    // Identify the cubie by its colour set.
    let found = -1;
    for (let j = 0; j < 8; j++) {
      const cc = CORNER_COLOR[j];
      if (
        ((cols[0] === cc[0] || cols[0] === cc[1] || cols[0] === cc[2]) &&
          (cols[1] === cc[0] || cols[1] === cc[1] || cols[1] === cc[2]) &&
          (cols[2] === cc[0] || cols[2] === cc[1] || cols[2] === cc[2]))
      ) {
        found = j;
        break;
      }
    }
    cp[i] = found;
  }
  for (let i = 0; i < 12; i++) {
    const c0 = f[EDGE_FACELET[i][0]];
    const c1 = f[EDGE_FACELET[i][1]];
    // Identify the edge cubie first: the orientation rule depends on the
    // cubie's own primary colour (U/D for a U/D-layer edge, F/B for a
    // middle-layer edge), not on the position it happens to sit in.
    let found = -1;
    for (let j = 0; j < 12; j++) {
      const ec = EDGE_COLOR[j];
      if ((c0 === ec[0] && c1 === ec[1]) || (c0 === ec[1] && c1 === ec[0])) {
        found = j;
        break;
      }
    }
    ep[i] = found;
    const primaryIsUD = EDGE_COLOR[found][0] === 0 || EDGE_COLOR[found][0] === 3;
    const primaryAtSlot0 = primaryIsUD ? c0 === 0 || c0 === 3 : c0 === 2 || c0 === 5;
    eo[i] = primaryAtSlot0 ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

function cubieToFacelet(c: Cubie): string {
  const f: number[] = new Array<number>(54);
  // Centres never move: face f's centre carries colour f.
  for (let face = 0; face < 6; face++) f[face * 9 + 4] = face;
  for (let i = 0; i < 8; i++) {
    for (let k = 0; k < 3; k++) {
      f[CORNER_FACELET[i][(c.co[i] + k) % 3]] = CORNER_COLOR[c.cp[i]][k];
    }
  }
  for (let i = 0; i < 12; i++) {
    f[EDGE_FACELET[i][c.eo[i]]] = EDGE_COLOR[c.ep[i]][0];
    f[EDGE_FACELET[i][1 - c.eo[i]]] = EDGE_COLOR[c.ep[i]][1];
  }
  return f.map((v) => COLOR_LETTER[v]).join("");
}

function isSolvedFacelet(facelets: string): boolean {
  for (let face = 0; face < 6; face++) {
    const ch = facelets[face * 9];
    for (let i = 1; i < 9; i++) {
      if (facelets[face * 9 + i] !== ch) return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Coordinates. Twist (0..2186), flip (0..2047), slice (0..494),
// corner permutation (0..40319), UD-edge permutation (0..40319),
// E-slice edge permutation (0..23).
// ---------------------------------------------------------------------------
function factorial(n: number): number {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

// Binomial coefficients C(n,k) for n up to 12.
const BINOM: number[][] = (() => {
  const t: number[][] = [];
  for (let n = 0; n <= 12; n++) {
    t.push(new Array<number>(13).fill(0));
    t[n][0] = 1;
    if (n > 0) {
      for (let k = 1; k <= n; k++) t[n][k] = t[n - 1][k - 1] + t[n - 1][k];
    }
  }
  return t;
})();

function getTwist(c: Cubie): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + c.co[i];
  return t;
}

function getFlip(c: Cubie): number {
  let t = 0;
  for (let i = 10; i >= 0; i--) t = t * 2 + c.eo[i];
  return t;
}

// Rank of the 4-element subset of slots holding E-slice edges (colex order).
function getSlice(c: Cubie): number {
  let rank = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] >= 8) {
      rank += BINOM[i][k + 1];
      k++;
    }
  }
  return rank;
}

function getCornerPerm(c: Cubie): number {
  let rank = 0;
  for (let i = 0; i < 8; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 8; j++) if (c.cp[j] < c.cp[i]) smaller++;
    rank += smaller * factorial(7 - i);
  }
  return rank;
}

function getEdgePerm(c: Cubie): number {
  // Permutation of the eight U/D-layer edges (positions 0..7).
  let rank = 0;
  for (let i = 0; i < 8; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 8; j++) if (c.ep[j] < c.ep[i]) smaller++;
    rank += smaller * factorial(7 - i);
  }
  return rank;
}

function getSlicePerm(c: Cubie): number {
  // Permutation of the four E-slice edges, in slot order.
  const seq: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) seq.push(c.ep[i] - 8);
  let rank = 0;
  for (let i = 0; i < 4; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 4; j++) if (seq[j] < seq[i]) smaller++;
    rank += smaller * factorial(3 - i);
  }
  return rank;
}

function twistToCubie(twist: number): Cubie {
  const c = identityCubie();
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    c.co[i] = twist % 3;
    sum += c.co[i];
    twist = Math.floor(twist / 3);
  }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}

function flipToCubie(flip: number): Cubie {
  const c = identityCubie();
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    c.eo[i] = flip % 2;
    sum += c.eo[i];
    flip = Math.floor(flip / 2);
  }
  c.eo[11] = sum % 2;
  return c;
}

function sliceToCubie(slice: number): Cubie {
  // Unrank the 4-subset (colex): find the four slots holding slice edges.
  const c = identityCubie();
  const slots: number[] = [];
  let remaining = slice;
  let k = 4;
  for (let i = 11; i >= 0 && k > 0; i--) {
    const b = BINOM[i][k];
    if (remaining >= b) {
      remaining -= b;
      slots.push(i);
      k--;
    }
  }
  slots.reverse();
  const others = [0, 1, 2, 3, 4, 5, 6, 7];
  let oi = 0;
  let si = 0;
  for (let i = 0; i < 12; i++) {
    if (si < 4 && slots[si] === i) {
      c.ep[i] = 8 + si;
      si++;
    } else {
      c.ep[i] = others[oi++];
    }
  }
  return c;
}

function cornerPermToCubie(rank: number): Cubie {
  const c = identityCubie();
  const pool = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const f = factorial(7 - i);
    const idx = Math.floor(rank / f);
    rank %= f;
    c.cp[i] = pool.splice(idx, 1)[0];
  }
  return c;
}

function edgePermToCubie(rank: number): Cubie {
  const c = identityCubie();
  const pool = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const f = factorial(7 - i);
    const idx = Math.floor(rank / f);
    rank %= f;
    c.ep[i] = pool.splice(idx, 1)[0];
  }
  return c;
}

function slicePermToCubie(rank: number): Cubie {
  const c = identityCubie();
  const pool = [0, 1, 2, 3];
  const seq: number[] = [];
  for (let i = 0; i < 4; i++) {
    const f = factorial(3 - i);
    const idx = Math.floor(rank / f);
    rank %= f;
    seq.push(pool.splice(idx, 1)[0]);
  }
  for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + seq[i];
  return c;
}

// ---------------------------------------------------------------------------
// Move tables for the coordinates. Each table maps (coordinate, move) to the
// new coordinate. Built once at startup by applying the move to a cubie
// that carries only that coordinate.
// ---------------------------------------------------------------------------
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CORN_PERM = 40320;
const N_EDGE_PERM = 40320;
const N_SLICE_PERM = 24;
// The solved cube's slice coordinate: the four E-slice edges sit in slots
// 8, 9, 10, 11, whose colex rank is C(8,1)+C(9,2)+C(10,3)+C(11,4) = 494.
// (Twist, flip, corner permutation, UD-edge permutation and E-slice
// permutation are all 0 when solved; only the slice coordinate is not.)
const SLICE_SOLVED = 494;

let twistMove: Int32Array;
let flipMove: Int32Array;
let sliceMove: Int32Array;
let cornMove: Int32Array;
let edgeMove: Int32Array;
let slicePermMove: Int32Array;

function buildMoveTables(): void {
  twistMove = new Int32Array(N_TWIST * 18);
  for (let t = 0; t < N_TWIST; t++) {
    const base = twistToCubie(t);
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = getTwist(applyMove(base, m));
  }
  flipMove = new Int32Array(N_FLIP * 18);
  for (let t = 0; t < N_FLIP; t++) {
    const base = flipToCubie(t);
    for (let m = 0; m < 18; m++) flipMove[t * 18 + m] = getFlip(applyMove(base, m));
  }
  sliceMove = new Int32Array(N_SLICE * 18);
  for (let t = 0; t < N_SLICE; t++) {
    const base = sliceToCubie(t);
    for (let m = 0; m < 18; m++) sliceMove[t * 18 + m] = getSlice(applyMove(base, m));
  }
  cornMove = new Int32Array(N_CORN_PERM * 18);
  for (let t = 0; t < N_CORN_PERM; t++) {
    const base = cornerPermToCubie(t);
    for (let m = 0; m < 18; m++) cornMove[t * 18 + m] = getCornerPerm(applyMove(base, m));
  }
  edgeMove = new Int32Array(N_EDGE_PERM * 18);
  for (let t = 0; t < N_EDGE_PERM; t++) {
    const base = edgePermToCubie(t);
    for (let m = 0; m < 18; m++) edgeMove[t * 18 + m] = getEdgePerm(applyMove(base, m));
  }
  slicePermMove = new Int32Array(N_SLICE_PERM * 18);
  for (let t = 0; t < N_SLICE_PERM; t++) {
    const base = slicePermToCubie(t);
    for (let m = 0; m < 18; m++) slicePermMove[t * 18 + m] = getSlicePerm(applyMove(base, m));
  }
}

// ---------------------------------------------------------------------------
// Pruning tables, filled by breadth-first search from the solved state.
// sliceTwist / sliceFlip guide phase 1; cornSlice / edgeSlice guide phase 2.
// A value of 255 means unreachable (and therefore pruned, correctly).
// ---------------------------------------------------------------------------
let sliceTwist: Uint8Array;
let sliceFlip: Uint8Array;
let cornSlice: Uint8Array;
let edgeSlice: Uint8Array;

function bfs2D(
  nA: number,
  nB: number,
  moveA: Int32Array,
  moveB: Int32Array,
  moves: number[],
  start = 0,
): Uint8Array {
  const size = nA * nB;
  const depth = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  depth[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = depth[cur];
    const a = Math.floor(cur / nB);
    const b = cur % nB;
    for (let mi = 0; mi < moves.length; mi++) {
      const m = moves[mi];
      const na = moveA[a * 18 + m];
      const nb = moveB[b * 18 + m];
      const idx = na * nB + nb;
      if (depth[idx] === 255) {
        depth[idx] = d + 1;
        queue[tail++] = idx;
      }
    }
  }
  return depth;
}

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

function buildPruningTables(): void {
  // Phase-1 tables measure distance TO the solved state, so the search
  // starts at (slice=solved, twist/flip=0).
  sliceTwist = bfs2D(N_SLICE, N_TWIST, sliceMove, twistMove, ALL_MOVES, SLICE_SOLVED * N_TWIST);
  sliceFlip = bfs2D(N_SLICE, N_FLIP, sliceMove, flipMove, ALL_MOVES, SLICE_SOLVED * N_FLIP);
  cornSlice = bfs2D(N_CORN_PERM, N_SLICE_PERM, cornMove, slicePermMove, PHASE2_MOVES);
  edgeSlice = bfs2D(N_EDGE_PERM, N_SLICE_PERM, edgeMove, slicePermMove, PHASE2_MOVES);
}

let tablesBuilt = false;
function ensureTables(): void {
  if (tablesBuilt) return;
  buildMoveTables();
  buildPruningTables();
  tablesBuilt = true;
}

// ---------------------------------------------------------------------------
// Two-phase search. All decisions depend only on node counts and a fixed
// move order, so the result is deterministic for a given input.
// ---------------------------------------------------------------------------
interface SearchResult {
  moves: number[] | null;
  nodes: number;
}

// The deepest phase-1 search ever needed. The slice/twist and slice/flip
// pruning tables top out at depth 9, but those are distances in the two
// projections, not in the full (twist, flip, slice) space: a cube can need
// a few more moves to satisfy both projections at once. Kociemba's
// phase-1 depth is bounded by 12, so the cap is 12.
const D1MAX = 12;
const TOTAL_CAP = 24;

function solveOrientation(cube: Cubie, nodeBudget: number, targetLen = 0): SearchResult {
  let nodes = 0;
  let aborted = false;
  const path = new Array<number>(40);
  const path2 = new Array<number>(24);
  let best: number[] | null = null;
  let bestLen = TOTAL_CAP + 1;

  const initTw = getTwist(cube);
  const initFl = getFlip(cube);
  const initSl = getSlice(cube);
  const h1root = Math.max(
    sliceTwist[initSl * N_TWIST + initTw],
    sliceFlip[initSl * N_FLIP + initFl],
  );

  // Phase 2: plain depth-first search with a fixed limit. Returns the
  // phase-2 length found, or -1. Writes moves into path2.
  function dfs2(
    d: number,
    limit: number,
    prevFace: number,
    c0: number,
    e0: number,
    s0: number,
  ): number {
    if (c0 === 0 && e0 === 0 && s0 === 0) return d;
    if (d === limit) return -1;
    const h = Math.max(cornSlice[c0 * 24 + s0], edgeSlice[e0 * 24 + s0]);
    if (h === 255 || d + h > limit) return -1;
    for (let mi = 0; mi < PHASE2_MOVES.length; mi++) {
      if (aborted) return -1;
      const m = PHASE2_MOVES[mi];
      const f = FACE_OF_MOVE[m];
      if (f === prevFace) continue;
      if (OPPOSITE_FACE[f] === prevFace && f < prevFace) continue;
      nodes++;
      if (nodes > nodeBudget) {
        aborted = true;
        return -1;
      }
      path2[d] = m;
      const r = dfs2(
        d + 1,
        limit,
        f,
        cornMove[c0 * 18 + m],
        edgeMove[e0 * 18 + m],
        slicePermMove[s0 * 18 + m],
      );
      if (r >= 0) return r;
    }
    return -1;
  }

  // Shortest phase-2 solution of length at most maxLen, or null.
  // Iterative deepening on the phase-2 limit, so the first success is
  // the shortest for this subgroup state.
  function solvePhase2(c0: number, e0: number, s0: number, maxLen: number): number[] | null {
    const h2 = Math.max(cornSlice[c0 * 24 + s0], edgeSlice[e0 * 24 + s0]);
    if (h2 === 255) return null;
    for (let limit2 = h2; limit2 <= maxLen; limit2++) {
      if (aborted) return null;
      const r = dfs2(0, limit2, -1, c0, e0, s0);
      if (r >= 0) return path2.slice(0, r);
    }
    return null;
  }

  // Phase-1 depth-first search bounded by depth d1cap. At every phase-1
  // goal node the phase-2 coordinates are recomputed by replaying the
  // phase-1 moves (they are only defined inside the subgroup), and phase 2
  // runs with a limit tied to the best total found so far, so the search
  // is a branch-and-bound over the best total.
  function dfs1(
    d: number,
    d1cap: number,
    prevFace: number,
    tw: number,
    fl: number,
    sl: number,
  ): void {
    if (aborted || bestLen <= targetLen) return;
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
      let c = cube;
      for (let i = 0; i < d; i++) c = applyMove(c, path[i]);
      const c0 = getCornerPerm(c);
      const e0 = getEdgePerm(c);
      const s0 = getSlicePerm(c);
      const h2 = Math.max(cornSlice[c0 * 24 + s0], edgeSlice[e0 * 24 + s0]);
      if (h2 !== 255 && d + h2 < bestLen) {
        const p2 = solvePhase2(c0, e0, s0, bestLen - d - 1);
        if (p2 !== null) {
          best = path.slice(0, d).concat(p2);
          bestLen = d + p2.length;
        }
      }
    }
    if (d === d1cap) return;
    const h = Math.max(sliceTwist[sl * N_TWIST + tw], sliceFlip[sl * N_FLIP + fl]);
    if (h === 255 || d + h > d1cap) return;
    for (let m = 0; m < 18; m++) {
      if (aborted || bestLen <= targetLen) return;
      const f = FACE_OF_MOVE[m];
      if (f === prevFace) continue;
      if (OPPOSITE_FACE[f] === prevFace && f < prevFace) continue;
      nodes++;
      if (nodes > nodeBudget) {
        aborted = true;
        return;
      }
      path[d] = m;
      dfs1(
        d + 1,
        d1cap,
        f,
        twistMove[tw * 18 + m],
        flipMove[fl * 18 + m],
        sliceMove[sl * 18 + m],
      );
    }
  }

  // Iterate the phase-1 depth from its lower bound upward. The shallowest
  // phase-1 prefixes are tried first, so the first solutions found are
  // already short, and the branch-and-bound limit tightens from there.
  // Once the phase-1 depth reaches the best total found, no shorter total
  // is possible and the search stops.
  for (let d1 = h1root === 255 ? 0 : h1root; d1 <= D1MAX; d1++) {
    if (d1 >= bestLen) break;
    if (aborted || bestLen <= targetLen) break;
    dfs1(0, d1, -1, initTw, initFl, initSl);
  }
  return { moves: best, nodes };
}

function inverseMove(m: number): number {
  const f = Math.floor(m / 3);
  const p = m % 3;
  return f * 3 + ((3 - p) % 3);
}

function applyMoveList(cube: Cubie, moves: number[]): Cubie {
  let c = cube;
  for (const m of moves) c = applyMove(c, m);
  return c;
}

function movesToString(moves: number[]): string {
  return moves.map((m) => MOVE_NAMES[m]).join(" ");
}

// ---------------------------------------------------------------------------
// Whole-cube rotations ("six views"). A rotation is a 3x3 integer matrix;
// the facelet permutation is derived from 3D positions, so no table is
// hand-written. A move on the rotated cube's face f is a move on the
// original cube's face invRotFace[f], with the same power.
// ---------------------------------------------------------------------------
const FACE_NORMAL: number[][] = [
  [0, 1, 0], // U
  [1, 0, 0], // R
  [0, 0, 1], // F
  [0, -1, 0], // D
  [-1, 0, 0], // L
  [0, 0, -1], // B
];

// Face indices here are Kociemba order (U=0, R=1, F=2, D=3, L=4, B=5),
// which is the facelet-string order. Moves use a different face order
// (U=0, D=1, R=2, L=3, F=4, B=5); translate between them when a rotation
// maps a move back to the original cube.
const KC_TO_MOVE = [0, 2, 4, 1, 3, 5];
const MOVE_TO_KC = [0, 3, 1, 4, 2, 5];

function faceletPosition(face: number, r: number, c: number): number[] {
  switch (face) {
    case 0: return [c - 1, 1, r - 1]; // U
    case 1: return [1, 1 - r, 1 - c]; // R
    case 2: return [c - 1, 1 - r, 1]; // F
    case 3: return [c - 1, -1, 1 - r]; // D
    case 4: return [-1, 1 - r, c - 1]; // L
    default: return [1 - c, 1 - r, -1]; // B
  }
}

function positionToRC(face: number, p: number[]): [number, number] {
  switch (face) {
    case 0: return [p[2] + 1, p[0] + 1]; // U
    case 1: return [1 - p[1], 1 - p[2]]; // R
    case 2: return [1 - p[1], p[0] + 1]; // F
    case 3: return [1 - p[2], p[0] + 1]; // D
    case 4: return [1 - p[1], p[2] + 1]; // L
    default: return [1 - p[1], 1 - p[0]]; // B
  }
}

function cross(a: number[], b: number[]): number[] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function matVec(m: number[][], v: number[]): number[] {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

function faceFromNormal(n: number[]): number {
  for (let f = 0; f < 6; f++) {
    const fn = FACE_NORMAL[f];
    if (fn[0] === n[0] && fn[1] === n[1] && fn[2] === n[2]) return f;
  }
  return -1;
}

interface Rotation {
  perm: number[]; // perm[i] = where facelet i moves to
  invRotFace: number[]; // rotated face -> original face
}

// (newU, newF) pairs for the six views, in Kociemba face order.
const VIEW_PAIRS: [number, number][] = [
  [0, 2], // identity: U up, F front
  [1, 2], // R up
  [2, 3], // F up
  [3, 2], // D up
  [4, 2], // L up
  [5, 0], // B up
];

function buildRotation(newU: number, newF: number): Rotation {
  const nU = FACE_NORMAL[newU];
  const nF = FACE_NORMAL[newF];
  const nR = cross(nU, nF);
  const newR = faceFromNormal(nR);
  // Rows: [normal of the face that becomes R, of the one that becomes U,
  // of the one that becomes F].
  const m = [FACE_NORMAL[newR], nU, nF];
  const perm = new Array<number>(54);
  for (let face = 0; face < 6; face++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const i = face * 9 + r * 3 + c;
        const p = faceletPosition(face, r, c);
        const p2 = matVec(m, p);
        const n2 = matVec(m, FACE_NORMAL[face]);
        const nf = faceFromNormal(n2);
        const [r2, c2] = positionToRC(nf, p2);
        perm[i] = nf * 9 + r2 * 3 + c2;
      }
    }
  }
  // rotFace[f] = face that old face f maps to.
  const rotFace = new Array<number>(6);
  for (let f = 0; f < 6; f++) {
    rotFace[f] = faceFromNormal(matVec(m, FACE_NORMAL[f]));
  }
  const invRotFace = new Array<number>(6);
  for (let f = 0; f < 6; f++) invRotFace[rotFace[f]] = f;
  return { perm, invRotFace };
}

const ROTATIONS: Rotation[] = VIEW_PAIRS.map(([u, f]) => buildRotation(u, f));

function rotateFacelets(facelets: string, rot: Rotation): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[rot.perm[i]] = facelets[i];
  return out.join("");
}

function mapMovesBack(moves: number[], rot: Rotation): number[] {
  return moves.map((m) => {
    const f = FACE_OF_MOVE[m];
    const p = m % 3;
    // Move face -> Kociemba face -> original Kociemba face -> move face.
    const origFace = KC_TO_MOVE[rot.invRotFace[MOVE_TO_KC[f]]];
    return origFace * 3 + p;
  });
}

function verifySolution(facelets: string, moves: number[]): boolean {
  let c = faceletToCubie(facelets);
  c = applyMoveList(c, moves);
  return isSolvedFacelet(cubieToFacelet(c));
}

function validFacelets(facelets: string): boolean {
  if (facelets.length !== 54) return false;
  const counts: Record<string, number> = { U: 0, R: 0, F: 0, D: 0, L: 0, B: 0 };
  for (const ch of facelets) {
    if (!(ch in counts)) return false;
    counts[ch]++;
  }
  return Object.values(counts).every((n) => n === 9);
}

// Solve one cube: six orientations, then single premoves, keeping the
// shortest verified solution. nodeBudget is shared across all attempts.
function solveCube(facelets: string, nodeBudget: number): string {
  if (!validFacelets(facelets)) return "";
  const original = faceletToCubie(facelets);
  let best: number[] | null = null;
  let used = 0;
  // Each orientation gets up to 12M nodes, taken sequentially from the
  // shared budget: a single orientation needs ~11M nodes to exhaust its
  // phase-1 tree, so an even six-way split (3.3M each) starves every
  // orientation before it finds its best solution. Sequential allocation
  // lets the early orientations finish and leaves the rest for the later
  // ones; the search stops early once a solution at the target length is
  // found.
  const PER_ORIENTATION_CAP = 12000000;
  const GOOD_ENOUGH = 15;

  for (let v = 0; v < ROTATIONS.length; v++) {
    if (best !== null && best.length <= GOOD_ENOUGH) break;
    if (used >= nodeBudget) break;
    const rot = ROTATIONS[v];
    const rotated = v === 0 ? facelets : rotateFacelets(facelets, rot);
    const cube = v === 0 ? original : faceletToCubie(rotated);
    const res = solveOrientation(
      cube,
      Math.min(PER_ORIENTATION_CAP, nodeBudget - used),
      GOOD_ENOUGH,
    );
    used += res.nodes;
    if (res.moves === null) continue;
    const mapped = v === 0 ? res.moves : mapMovesBack(res.moves, rot);
    if (!verifySolution(facelets, mapped)) continue;
    if (best === null || mapped.length < best.length) best = mapped;
  }

  // Single premoves: try solving p * cube, answer with p^-1 first.
  if (best === null || best.length > GOOD_ENOUGH) {
    const remaining = nodeBudget - used;
    if (remaining > 180000) {
      const perPremove = Math.floor(remaining / 18);
      for (let p = 0; p < 18; p++) {
        if (best !== null && best.length <= GOOD_ENOUGH) break;
        if (used >= nodeBudget) break;
        const target = best === null ? 20 : best.length - 2;
        const premoved = applyMove(original, p);
        const res = solveOrientation(premoved, Math.min(perPremove, nodeBudget - used), target);
        used += res.nodes;
        if (res.moves === null || res.moves.length > target) continue;
        const candidate = [inverseMove(p), ...res.moves];
        if (best !== null && candidate.length >= best.length) continue;
        if (!verifySolution(facelets, candidate)) continue;
        best = candidate;
      }
    }
  }

  return best === null ? "" : movesToString(best);
}

// ---------------------------------------------------------------------------
// Input / output. The grader mounts the instances read-only at
// $MAKEFUN_INPUT_DIR and gives the program a writable $MAKEFUN_OUTPUT_DIR.
// The program is defensive about layout: it reads every 54-letter facelet
// string it finds under the input directory (files named cube.txt first,
// then any .txt file), in sorted path order; with nothing usable there it
// reads such lines from stdin. Answers go to stdout (one move string per
// line, in input order) and to $MAKEFUN_OUTPUT_DIR/solution.txt.
// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const NODE_BUDGET_PER_CUBE = 30000000;

const FACELET_LINE = /^[URFDLB]{54}$/;

function walkFiles(dir: string, out: string[]): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) walkFiles(full, out);
    else if (e.isFile()) out.push(full);
  }
}

function instancesFromText(text: string, out: string[]): void {
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (FACELET_LINE.test(line)) out.push(line);
  }
}

function collectInstances(): string[] {
  const instances: string[] = [];
  const files: string[] = [];
  walkFiles(INPUT_DIR, files);
  files.sort();
  // cube.txt files first, in path order, then any other .txt file.
  const ordered = [
    ...files.filter((f) => path.basename(f).toLowerCase() === "cube.txt"),
    ...files.filter((f) => path.basename(f).toLowerCase() !== "cube.txt"),
  ];
  for (const file of ordered) {
    let text = "";
    try {
      text = fs.readFileSync(file, "utf-8");
    } catch {
      continue;
    }
    instancesFromText(text, instances);
  }
  if (instances.length === 0) {
    // Nothing usable under the input directory. (No stdin fallback: a
    // blocking read on stdin could hang the graded run, and the harness
    // always places the instances at $MAKEFUN_INPUT_DIR.)
  }
  return instances;
}

function main(): void {
  ensureTables();
  const instances = collectInstances();
  const answers: string[] = [];
  for (const facelets of instances) {
    answers.push(solveCube(facelets, NODE_BUDGET_PER_CUBE));
  }
  const out = answers.length > 0 ? answers.join("\n") + "\n" : "";
  process.stdout.write(out);
  try {
    fs.mkdirSync(OUTPUT_DIR, { recursive: true });
    fs.writeFileSync(path.join(OUTPUT_DIR, "solution.txt"), out, "utf-8");
  } catch {
    // The output directory may be unavailable; stdout is the primary channel.
  }
}

main();
