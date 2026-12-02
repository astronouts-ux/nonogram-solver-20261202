// Nonogram solver, written from scratch for the make.fun nonogram competition.
// Strategy: exact line solving by forward/backward dynamic programming
// (a cell is fixed only when every placement consistent with the known cells
// agrees on it), iterated to a fixpoint over all rows and columns; then
// probing (try each unknown cell both ways; a contradiction fixes the cell
// the other way) until no more fixes; then depth-first search that branches
// on the placements of the most constrained line. Fully deterministic:
// fixed iteration order, work-based budgets, no clock, no randomness.
//
// Entry contract (kit): node /bot/main.ts on Node 22; reads
// MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt ('#' filled, '.' empty, one line per
// row). Plain JavaScript only, so Node 22 type-stripping runs it as-is.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work-based budgets (deterministic: never the wall clock).
const MAX_PROBES_PER_PUZZLE = 120000;
const MAX_PROBE_ROUNDS = 40;
const MAX_NODES_PER_PUZZLE = 60;
const MAX_NODES_TOTAL = 300;
const PLACEMENT_CAP = 64; // branch on a line only when it has at most this many placements
let nodesUsed = 0;

// Scratch buffers reused by the line DP (single-threaded, no reentrancy).
// Max line length 70, max blocks ~35: (71 x 36) cells each.
const SCRATCH_N = 71;
const SCRATCH_M = 36;
const SCRATCH_SIZE = SCRATCH_N * SCRATCH_M;
const sA = new Uint8Array(SCRATCH_SIZE);
const sB = new Uint8Array(SCRATCH_SIZE);
const sS = new Uint8Array(SCRATCH_SIZE);
const sE = new Uint8Array(SCRATCH_SIZE);
const sEmptyPref = new Int32Array(SCRATCH_N + 1);
const sCntA = new Float64Array(SCRATCH_SIZE);
const sCntB = new Float64Array(SCRATCH_SIZE);

// ---------------------------------------------------------------- parsing
function parsePuzzle(text) {
  const lines = text
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clues = [];
  for (let i = 1; i < lines.length; i++) {
    const nums = lines[i].split(/\s+/).map(Number);
    clues.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  return { W, H, rowClues: clues.slice(0, H), colClues: clues.slice(H, H + W) };
}

// ------------------------------------------------------- exact line solver
// vals: array-like of length n with UNKNOWN/FILLED/EMPTY; clue: block lengths.
// Returns { ok: false } on contradiction, else { ok: true, changes: [[idx, val]] }
// with every cell forced by the line's clue and the known cells.
// A[i][j]: first j blocks placeable in first i cells.
// B[i][j]: same, with cell i-1 empty (a separator right before cell i).
// S[i][j]: blocks j.. placeable in cells i..n-1.
// E[i][j]: same, with cell i empty.
function solveLine(vals, n, clue) {
  const m = clue.length;
  const st = m + 1; // stride
  sA.fill(0);
  sB.fill(0);
  sS.fill(0);
  sE.fill(0);
  sEmptyPref[0] = 0;
  for (let i = 0; i < n; i++) sEmptyPref[i + 1] = sEmptyPref[i] + (vals[i] === EMPTY ? 1 : 0);
  const blockClear = (s, len) => sEmptyPref[s + len] - sEmptyPref[s] === 0;

  sB[0] = 1;
  sA[0] = 1;
  for (let i = 1; i <= n; i++) {
    const prev = vals[i - 1];
    const bi = i * st;
    const ai = (i - 1) * st;
    for (let j = 0; j <= m; j++) sB[bi + j] = prev !== FILLED && sA[ai + j] ? 1 : 0;
    for (let j = 0; j <= m; j++) {
      let ok = sB[bi + j];
      if (!ok && j > 0) {
        const len = clue[j - 1];
        if (len <= i && blockClear(i - len, len)) {
          ok = i - len === 0 ? (j === 1 ? 1 : 0) : sB[(i - len) * st + (j - 1)];
        }
      }
      sA[bi + j] = ok ? 1 : 0;
    }
  }
  if (!sA[n * st + m]) return { ok: false };

  sS[n * st + m] = 1;
  sE[n * st + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const ei = i * st;
    const si = (i + 1) * st;
    for (let j = 0; j <= m; j++) sE[ei + j] = vals[i] !== FILLED && sS[si + j] ? 1 : 0;
    for (let j = 0; j <= m; j++) {
      let ok = sE[ei + j];
      if (!ok && j < m) {
        const len = clue[j];
        if (len <= n - i && blockClear(i, len)) {
          ok = i + len === n ? (j === m - 1 ? 1 : 0) : sE[(i + len) * st + (j + 1)];
        }
      }
      sS[ei + j] = ok ? 1 : 0;
    }
  }

  const changes = [];
  for (let p = 0; p < n; p++) {
    if (vals[p] !== UNKNOWN) continue;
    let canEmpty = false;
    for (let j = 0; j <= m; j++) {
      if (sB[(p + 1) * st + j] && sE[p * st + j]) {
        canEmpty = true;
        break;
      }
    }
    let canFill = false;
    for (let j = 0; j < m && !canFill; j++) {
      const len = clue[j];
      const sMin = Math.max(0, p - len + 1);
      const sMax = Math.min(p, n - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockClear(s, len)) continue;
        const pre = s === 0 ? j === 0 : !!sB[s * st + j];
        if (!pre) continue;
        const suf = s + len === n ? j === m - 1 : !!sE[(s + len) * st + (j + 1)];
        if (suf) {
          canFill = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return { ok: false };
    if (canFill && !canEmpty) changes.push([p, FILLED]);
    else if (canEmpty && !canFill) changes.push([p, EMPTY]);
  }
  return { ok: true, changes };
}

// Count consistent placements of a line, capped at cap (returns cap when >= cap).
function countPlacements(vals, n, clue, cap) {
  const m = clue.length;
  const st = m + 1;
  sCntA.fill(0);
  sCntB.fill(0);
  sEmptyPref[0] = 0;
  for (let i = 0; i < n; i++) sEmptyPref[i + 1] = sEmptyPref[i] + (vals[i] === EMPTY ? 1 : 0);
  sCntB[0] = 1;
  sCntA[0] = 1;
  for (let i = 1; i <= n; i++) {
    const bi = i * st;
    const ai = (i - 1) * st;
    for (let j = 0; j <= m; j++) sCntB[bi + j] = vals[i - 1] !== FILLED ? sCntA[ai + j] : 0;
    for (let j = 0; j <= m; j++) {
      let c = sCntB[bi + j];
      if (j > 0) {
        const len = clue[j - 1];
        if (len <= i && sEmptyPref[i] - sEmptyPref[i - len] === 0) {
          c += i - len === 0 ? (j === 1 ? 1 : 0) : sCntB[(i - len) * st + (j - 1)];
        }
      }
      sCntA[bi + j] = c > cap ? cap : c;
    }
  }
  return sCntA[n * st + m];
}

// Enumerate all consistent placements of a line (at most `limit` of them).
// Each placement is an array of block start positions, in generation order.
function enumPlacements(vals, n, clue, limit) {
  const m = clue.length;
  const out = [];
  const starts = new Array(m);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (pos > 0 && vals[pos - 1] === FILLED) return; // separator cell must be empty
    if (j === m) {
      for (let k = pos; k < n; k++) if (vals[k] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j];
    let minRest = 0;
    for (let k = j + 1; k < m; k++) minRest += clue[k] + 1;
    for (let s = pos; s + len + minRest <= n; s++) {
      let ok = true;
      for (let k = pos; k < s; k++) {
        if (vals[k] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a filled cell in the forced-empty run blocks every later start too
      for (let k = s; k < s + len; k++) {
        if (vals[k] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------ propagation
// Queue-based: only lines touching a changed cell are re-solved.
// seedRows/seedCols: line indices to process first (all lines at the root).
// Returns false on contradiction.
function propagate(grid, W, H, rowClues, colClues, seedRows, seedCols) {
  const rowQ = seedRows.slice();
  const colQ = seedCols.slice();
  const inRQ = new Uint8Array(H);
  const inCQ = new Uint8Array(W);
  for (const r of rowQ) inRQ[r] = 1;
  for (const c of colQ) inCQ[c] = 1;
  const vals = new Array(Math.max(W, H));
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      inRQ[r] = 0;
      for (let c = 0; c < W; c++) vals[c] = grid[r * W + c];
      const res = solveLine(vals, W, rowClues[r]);
      if (!res.ok) return false;
      for (const [c, v] of res.changes) {
        grid[r * W + c] = v;
        if (!inCQ[c]) {
          colQ.push(c);
          inCQ[c] = 1;
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      inCQ[c] = 0;
      for (let r = 0; r < H; r++) vals[r] = grid[r * W + c];
      const res = solveLine(vals, H, colClues[c]);
      if (!res.ok) return false;
      for (const [r, v] of res.changes) {
        grid[r * W + c] = v;
        if (!inRQ[r]) {
          rowQ.push(r);
          inRQ[r] = 1;
        }
      }
    }
  }
  return true;
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function countUnknowns(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// --------------------------------------------------------------- probing
// One pass over the unknown cells in row-major order: try each cell both
// ways on a copy with propagation; a contradiction fixes the cell the other
// way in the real grid. Returns { ok, probes, fixes }.
function probePass(grid, W, H, rowClues, colClues, probeBudget) {
  let probes = 0;
  let fixes = 0;
  for (let idx = 0; idx < W * H; idx++) {
    if (probes >= probeBudget) break;
    if (grid[idx] !== UNKNOWN) continue;
    const r = Math.floor(idx / W);
    const c = idx % W;
    let contraF = false;
    let contraE = false;
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[idx] = v;
      probes++;
      if (!propagate(g2, W, H, rowClues, colClues, [r], [c])) {
        if (v === FILLED) contraF = true;
        else contraE = true;
        break;
      }
      if (probes >= probeBudget) break;
    }
    if (contraF && contraE) return { ok: false, probes, fixes };
    if (contraF || contraE) {
      grid[idx] = contraF ? EMPTY : FILLED;
      fixes++;
      if (!propagate(grid, W, H, rowClues, colClues, [r], [c])) {
        return { ok: false, probes, fixes };
      }
    }
  }
  return { ok: true, probes, fixes };
}

// Pick the line with the fewest consistent placements (>= 2) to branch on.
// Only the lines with the fewest unknown cells are evaluated (counting
// placements is the expensive step), which keeps a search node cheap.
// Returns { isRow, idx, count, vals } or null when no line has unknowns.
function pickBranchLine(grid, W, H, rowClues, colClues) {
  const vals = new Array(Math.max(W, H));
  // Pass 1: unknown counts, and the minimum.
  let minU = Infinity;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) u++;
    rowU[r] = u;
    if (u > 0 && u < minU) minU = u;
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) u++;
    colU[c] = u;
    if (u > 0 && u < minU) minU = u;
  }
  if (minU === Infinity) return null;
  // Pass 2: placement counts for the most constrained few lines only.
  let best = null;
  let evaluated = 0;
  const consider = (isRow, idx, n, clue) => {
    if (evaluated >= 8) return;
    const lineVals = vals;
    if (isRow) {
      for (let c = 0; c < W; c++) lineVals[c] = grid[idx * W + c];
    } else {
      for (let r = 0; r < H; r++) lineVals[r] = grid[r * W + idx];
    }
    evaluated++;
    const count = countPlacements(lineVals, n, clue, PLACEMENT_CAP + 1);
    if (count >= 2 && (!best || count < best.count)) {
      best = { isRow, idx, count, vals: lineVals.slice(0, n) };
    }
  };
  for (let r = 0; r < H && evaluated < 8; r++) {
    if (rowU[r] > 0 && rowU[r] <= minU + 2) consider(true, r, W, rowClues[r]);
    if (best && best.count === 2) return best;
  }
  for (let c = 0; c < W && evaluated < 8; c++) {
    if (colU[c] > 0 && colU[c] <= minU + 2) consider(false, c, H, colClues[c]);
    if (best && best.count === 2) return best;
  }
  if (best) return best;
  // Fallback (should not normally happen): first line with unknowns, so the
  // caller falls back to branching on a single cell of it.
  for (let r = 0; r < H; r++) {
    if (rowU[r] > 0) {
      for (let c = 0; c < W; c++) vals[c] = grid[r * W + c];
      return { isRow: true, idx: r, count: PLACEMENT_CAP + 1, vals: vals.slice(0, W) };
    }
  }
  return null;
}

// ------------------------------------------------------------------- search
function dfs(grid, W, H, rowClues, colClues, seedRows, seedCols, nodesLeft) {
  if (!propagate(grid, W, H, rowClues, colClues, seedRows, seedCols)) return null;
  if (isSolved(grid)) return grid;
  if (nodesLeft <= 0 || nodesUsed >= MAX_NODES_TOTAL) return null;
  nodesUsed++;
  nodesLeft--;

  const branch = pickBranchLine(grid, W, H, rowClues, colClues);
  if (!branch) return null; // no unknowns left but not solved: cannot happen

  if (branch.count <= PLACEMENT_CAP) {
    const n = branch.isRow ? W : H;
    const clue = branch.isRow ? rowClues[branch.idx] : colClues[branch.idx];
    const placements = enumPlacements(branch.vals, n, clue, PLACEMENT_CAP + 1);
    for (const starts of placements) {
      const g2 = grid.slice();
      const filled = new Uint8Array(n);
      for (let j = 0; j < clue.length; j++) {
        for (let k = 0; k < clue[j]; k++) filled[starts[j] + k] = 1;
      }
      const seedR = [];
      const seedC = [];
      if (branch.isRow) {
        const r = branch.idx;
        for (let c = 0; c < W; c++) g2[r * W + c] = filled[c] ? FILLED : EMPTY;
        for (let c = 0; c < W; c++) seedC.push(c);
      } else {
        const c = branch.idx;
        for (let r = 0; r < H; r++) g2[r * W + c] = filled[r] ? FILLED : EMPTY;
        for (let r = 0; r < H; r++) seedR.push(r);
      }
      const res = dfs(g2, W, H, rowClues, colClues, seedR, seedC, nodesLeft);
      if (res) return res;
      if (nodesUsed >= MAX_NODES_TOTAL) return null;
    }
    return null;
  }

  // Fallback: branch on a single unknown cell of the most constrained line.
  let cell = -1;
  if (branch.isRow) {
    const r = branch.idx;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        cell = r * W + c;
        break;
      }
    }
  } else {
    const c = branch.idx;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === UNKNOWN) {
        cell = r * W + c;
        break;
      }
    }
  }
  const r0 = Math.floor(cell / W);
  const c0 = cell % W;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const res = dfs(g2, W, H, rowClues, colClues, [r0], [c0], nodesLeft);
    if (res) return res;
    if (nodesUsed >= MAX_NODES_TOTAL) return null;
  }
  return null;
}

function solvePuzzle(p) {
  const { W, H, rowClues, colClues } = p;
  const grid = new Uint8Array(W * H);
  const allRows = [];
  const allCols = [];
  for (let r = 0; r < H; r++) allRows.push(r);
  for (let c = 0; c < W; c++) allCols.push(c);
  if (!propagate(grid, W, H, rowClues, colClues, allRows, allCols)) return null;

  // Probing rounds until no more fixes (or the probe budget runs out).
  let probesLeft = MAX_PROBES_PER_PUZZLE;
  for (let round = 0; round < MAX_PROBE_ROUNDS; round++) {
    if (isSolved(grid)) return grid;
    if (probesLeft <= 0) break;
    const res = probePass(grid, W, H, rowClues, colClues, probesLeft);
    probesLeft -= res.probes;
    if (!res.ok) return null;
    if (res.fixes === 0) break;
  }
  if (isSolved(grid)) return grid;

  return dfs(grid, W, H, rowClues, colClues, allRows, allCols, MAX_NODES_PER_PUZZLE);
}

// --------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  let grid = null;
  try {
    grid = solvePuzzle(p);
  } catch (e) {
    grid = null;
  }
  const rows = [];
  for (let r = 0; r < p.H; r++) {
    let s = '';
    for (let c = 0; c < p.W; c++) s += grid && grid[r * p.W + c] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
