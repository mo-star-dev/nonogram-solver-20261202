// Nonogram solver — make.fun entry program (free bounty, no entry fee).
// Node 22, built-in modules only, no network.
//
// FIXED version (2026-12-04): the submitted version timed out on the
// site grader because it budgeted the 60 s wall by the clock
// (Date.now) and deliberately spent the whole budget, so the run
// finished at ~60 s locally and past the wall on the grader's
// 1-CPU container — a timeout earns nothing on any column. It also
// cut searches off by the clock, so two executions could answer
// differently (the rules require byte-identical outputs and forbid
// reading the wall clock as a source of variation).
//
// This version budgets by WORK, never by the clock: a global counter
// counts the primitive operations (line solves and placement counts)
// and every stage stops when its work allowance is spent. The output
// is therefore a deterministic function of the input, and the total
// work is capped so the run finishes well inside 60 s on one CPU.
//
// It also adds full probing at the root: trying every unknown cell
// both ways with propagation. That cracks the 44x43 puzzle the old
// version never solved (probing forces ~250 cells and leaves ~26
// unknowns), while the 60-70 puzzles stay out of reach for any
// systematic search in this budget (their lines carry hundreds of
// thousands of placements and single-cell probing forces ~0 cells),
// so probing there aborts after one unproductive round.
//
// Input format (per puzzle, as given in the task):
//   /input/<id>/puzzle.txt
//     first line: "<width> <height>"
//     next <height> lines: one row clue per line ("0" = empty row)
//     next <width> lines: one column clue per line ("0" = empty column)
// Output:
//   /output/<id>/solution.txt
//     one line per row, exactly <width> chars, '#' = filled, '.' = empty.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Clues = number[][];

const UNKNOWN = -1;

// Deterministic work counter. Every primitive operation (one exact
// line solve, one placement count) adds 1. All budgets are counts
// of these, never wall-clock milliseconds, so the program's output
// depends only on its input.
let WORK = 0;

function parsePuzzle(text: string): { width: number; height: number; rows: Clues; cols: Clues } {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  if (lines.length < 1) throw new Error("empty puzzle");
  const first = lines[0].split(/\s+/).map(Number);
  if (first.length !== 2 || first.some((n) => !Number.isInteger(n) || n <= 0)) {
    throw new Error("first line must be '<width> <height>'");
  }
  const [width, height] = first;
  if (lines.length !== 1 + height + width) {
    throw new Error(`expected ${1 + height + width} lines, got ${lines.length} (w=${width} h=${height})`);
  }
  const clue = (line: string): number[] => {
    const parts = line.split(/\s+/).map(Number);
    if (parts.length === 1 && parts[0] === 0) return [];
    if (parts.some((n) => !Number.isInteger(n) || n <= 0)) throw new Error(`bad clue: ${line}`);
    return parts;
  };
  const rows: Clues = [];
  for (let i = 0; i < height; i++) rows.push(clue(lines[1 + i]));
  const cols: Clues = [];
  for (let i = 0; i < width; i++) cols.push(clue(lines[1 + height + i]));
  return { width, height, rows, cols };
}

function cluesFromGrid(grid: Int8Array, width: number, height: number): { rows: Clues; cols: Clues } {
  const lineClues = (line: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const v of line) {
      if (v === 1) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const rows: Clues = [];
  for (let r = 0; r < height; r++) {
    const line: number[] = [];
    for (let c = 0; c < width; c++) line.push(grid[r * width + c]);
    rows.push(lineClues(line));
  }
  const cols: Clues = [];
  for (let c = 0; c < width; c++) {
    const line: number[] = [];
    for (let r = 0; r < height; r++) line.push(grid[r * width + c]);
    cols.push(lineClues(line));
  }
  return { rows, cols };
}

function cluesEqual(a: Clues, b: Clues): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].length !== b[i].length) return false;
    for (let j = 0; j < a[i].length; j++) if (a[i][j] !== b[i][j]) return false;
  }
  return true;
}

// ---- Exact DP line solver (typed arrays, no per-call allocation) ----
// For one line against its clue, writes into `out` the cells every
// placement consistent with the known cells agrees on (UNKNOWN where
// placements disagree), and answers false when no placement fits.
// fwd[j][i]: blocks 0..j-1 fit in the prefix [0, i); bwd[j][i]:
// blocks j..k-1 fit in the suffix [i, L). Both are built from prefix
// counts of known-empty / known-filled cells, so each entry is O(1).
// A cell can be empty iff some split point j puts the first j blocks
// before it and the rest after it; it can be filled iff some block
// has a valid placement covering it (counted with a difference array).
let SL_fwd = new Uint8Array(0);
let SL_bwd = new Uint8Array(0);
let SL_emptyBefore = new Int32Array(0);
let SL_filledBefore = new Int32Array(0);
let SL_fillMark = new Int32Array(0);
let SL_canEmpty = new Uint8Array(0);

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  WORK++;
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const needF = (k + 1) * W1;
  const needB = (k + 1) * W2;
  if (SL_fwd.length < needF) SL_fwd = new Uint8Array(needF);
  if (SL_bwd.length < needB) SL_bwd = new Uint8Array(needB);
  if (SL_emptyBefore.length < W1) { SL_emptyBefore = new Int32Array(W1); SL_filledBefore = new Int32Array(W1); }
  if (SL_fillMark.length < W1) SL_fillMark = new Int32Array(W1);
  if (SL_canEmpty.length < L) SL_canEmpty = new Uint8Array(L);
  // Zero the tables: the loops below never write fwd[j][0] (j >= 1)
  // or bwd[j][L] (j < k), and these buffers are reused across calls,
  // so stale values from an earlier line would otherwise leak in as
  // phantom placements (both must be 0: no blocks fit in an empty
  // prefix/suffix).
  SL_fwd.fill(0, 0, needF);
  SL_bwd.fill(0, 0, needB);
  const fwd = SL_fwd;
  const bwd = SL_bwd;
  const emptyBefore = SL_emptyBefore;
  const filledBefore = SL_filledBefore;
  const fillMark = SL_fillMark;
  const canEmpty = SL_canEmpty;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === 0 ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== 1 && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) { canEmpty[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? 1 : 0;
  }
  return true;
}

// ---- Placement counting (same DP, counting paths, capped) ----
// Answers how many placements of the line are consistent with the
// known cells, up to cap + 1 (we only ever need to know whether the
// count is small). Counts are capped at every step, so they stay
// exact whenever the true count is <= cap.
let CP_cur = new Float64Array(0);
let CP_nxt = new Float64Array(0);
let CP_emptyBefore = new Int32Array(0);
let CP_filledBefore = new Int32Array(0);

function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  WORK++;
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  if (CP_cur.length < W1) { CP_cur = new Float64Array(W1); CP_nxt = new Float64Array(W1); }
  if (CP_emptyBefore.length < W1) { CP_emptyBefore = new Int32Array(W1); CP_filledBefore = new Int32Array(W1); }
  const cur = CP_cur;
  const nxt = CP_nxt;
  const emptyBefore = CP_emptyBefore;
  const filledBefore = CP_filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === 0 ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const limit = cap + 1;
  const add = (a: number, b: number): number => {
    const v = a + b;
    return v > limit ? limit : v;
  };
  // Row 0: no blocks in the prefix — 1 way iff the prefix has no
  // known-filled cell. Row j is built from row j-1: either the last
  // cell is empty (same row, previous column) or block j-1 ends here.
  for (let i = 0; i <= L; i++) cur[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    nxt[0] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== 1 ? nxt[i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v = add(v, cur[s]);
        else if (s >= 1 && line[s - 1] !== 1) v = add(v, cur[s - 1]);
      }
      nxt[i] = v > limit ? limit : v;
    }
    for (let i = 0; i <= L; i++) cur[i] = nxt[i];
  }
  return cur[L] > limit ? limit : cur[L];
}

// Whether a fully-known line (no UNKNOWN cells) satisfies its clue.
function lineMatches(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === 1) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---- Propagation: dirty-flag line solving to a fixpoint ----
// Only lines whose cells changed are re-run, and trial propagations
// start from just the changed cell or line, since the grid they copy
// is already at fixpoint. Row/column line buffers are reused.
let PG_rowLine = new Int8Array(0);
let PG_rowOut = new Int8Array(0);
let PG_colLine = new Int8Array(0);
let PG_colOut = new Int8Array(0);

function propagate(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, seed?: { rows?: number[]; cols?: number[] }): boolean {
  if (PG_rowLine.length < width) { PG_rowLine = new Int8Array(width); PG_rowOut = new Int8Array(width); }
  if (PG_colLine.length < height) { PG_colLine = new Int8Array(height); PG_colOut = new Int8Array(height); }
  const rowLine = PG_rowLine;
  const rowOut = PG_rowOut;
  const colLine = PG_colLine;
  const colOut = PG_colOut;
  const rowDirty = new Uint8Array(height);
  const colDirty = new Uint8Array(width);
  if (seed) {
    for (const r of seed.rows ?? []) rowDirty[r] = 1;
    for (const c of seed.cols ?? []) colDirty[c] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  for (let more = true; more;) {
    more = false;
    for (let r = 0; r < height; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      let unknown = 0;
      for (let c = 0; c < width; c++) {
        rowLine[c] = grid[r * width + c];
        if (rowLine[c] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // Fully-known line: nothing to force, but it must still
        // satisfy its clue — a branch may have completed it
        // inconsistently, and skipping the check would let an
        // invalid grid through as "solved". Check directly (cheap).
        if (!lineMatches(rowLine.subarray(0, width), rows[r])) return false;
        continue;
      }
      if (!solveLine(rowLine.subarray(0, width), rows[r], rowOut.subarray(0, width))) return false;
      for (let c = 0; c < width; c++) {
        if (rowOut[c] !== rowLine[c]) {
          grid[r * width + c] = rowOut[c];
          colDirty[c] = 1;
          more = true;
        }
      }
    }
    for (let c = 0; c < width; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let unknown = 0;
      for (let r = 0; r < height; r++) {
        colLine[r] = grid[r * width + c];
        if (colLine[r] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colLine.subarray(0, height), cols[c])) return false;
        continue;
      }
      if (!solveLine(colLine.subarray(0, height), cols[c], colOut.subarray(0, height))) return false;
      for (let r = 0; r < height; r++) {
        if (colOut[r] !== colLine[r]) {
          grid[r * width + c] = colOut[r];
          rowDirty[r] = 1;
          more = true;
        }
      }
    }
  }
  return true;
}

// ---- Line placement enumeration ----
// Enumerates the placements of one line consistent with its known
// cells, as full line assignments (1 = filled, 0 = empty), stopping
// after cap + 1 found (the caller only branches when there are few).
// A placement is a choice of start for every block; a known-filled
// cell must be covered by some block, which is checked at the leaf.
function enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
  WORK++;
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const starts: number[] = new Array(k).fill(0);
  // suffixMin[j] = minimum length blocks j..k-1 need (blocks + gaps)
  const suffixMin: number[] = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (j: number, pos: number): boolean => {
    if (out.length > cap) return false;
    if (j === k) {
      // every known-filled cell must be covered by a block
      const assign = new Int8Array(L).fill(0);
      for (let b = 0; b < k; b++) for (let i = 0; i < clue[b]; i++) assign[starts[b] + i] = 1;
      for (let i = 0; i < L; i++) if (line[i] === 1 && assign[i] !== 1) return true;
      out.push(assign);
      return true;
    }
    const len = clue[j];
    const maxStart = L - suffixMin[j];
    for (let s = pos; s <= maxStart; s++) {
      let ok = true;
      for (let i = 0; i < len; i++) if (line[s + i] === 0) { ok = false; break; }
      if (!ok) continue;
      // a known-filled cell strictly before s that no earlier block
      // covered, and that this block does not cover either, can never
      // be covered: prune. Earlier blocks end before pos, so any
      // filled cell in [pos, s) is uncovered.
      let bad = false;
      for (let i = pos; i < s; i++) if (line[i] === 1) { bad = true; break; }
      if (bad) break;
      starts[j] = s;
      if (!rec(j + 1, s + len + 1)) return false;
    }
    return true;
  };
  rec(0, 0);
  return out.length <= cap ? out : null;
}

// Copies one line of the grid into a scratch Int8Array.
let LL_buf = new Int8Array(0);
function readLine(grid: Int8Array, width: number, height: number, isRow: boolean, idx: number): Int8Array {
  const len = isRow ? width : height;
  if (LL_buf.length < len) LL_buf = new Int8Array(len);
  const out = LL_buf;
  for (let i = 0; i < len; i++) out[i] = grid[isRow ? idx * width + i : i * width + idx];
  return out.subarray(0, len);
}

// The line (row or column) with the fewest placements consistent
// with the known cells, counting up to cap + 1. Lines with no
// unknown cells are skipped (exactly one placement, nothing to do).
// Stops early when the work allowance is spent, returning the best
// line found so far (or null when none was scanned yet).
function bestLine(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, cap: number, workLimit: number): { isRow: boolean; idx: number; count: number } | null {
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  for (let r = 0; r < height; r++) {
    if (WORK >= workLimit) return best;
    let unk = 0;
    for (let c = 0; c < width; c++) if (grid[r * width + c] === UNKNOWN) unk++;
    if (unk === 0) continue;
    const line = readLine(grid, width, height, true, r);
    const n = countPlacements(line, rows[r], cap);
    if (n < 2) return { isRow: true, idx: r, count: n };
    if (best === null || n < best.count) best = { isRow: true, idx: r, count: n };
  }
  for (let c = 0; c < width; c++) {
    if (WORK >= workLimit) return best;
    let unk = 0;
    for (let r = 0; r < height; r++) if (grid[r * width + c] === UNKNOWN) unk++;
    if (unk === 0) continue;
    const line = readLine(grid, width, height, false, c);
    const n = countPlacements(line, cols[c], cap);
    if (n < 2) return { isRow: false, idx: c, count: n };
    if (best === null || n < best.count) best = { isRow: false, idx: c, count: n };
  }
  return best;
}

// ---- Full probing at the root ----
// Tries every unknown cell both ways with propagation; when one
// value contradicts, the other is forced. Runs in rounds until no
// cell is forced or the work allowance is spent. Returns false only
// when a cell contradicts both ways (no solution under the current
// partial grid — cannot happen at the root, since the generator
// plants a solution).
//
// Probing is the step that cracks the mid-size puzzles: on the
// 44x43 practice puzzle it forces ~250 cells over a few rounds and
// leaves ~26 unknowns. On the 60-70 puzzles it forces almost
// nothing, so the first round's yield decides: when a round forces
// fewer than 0.5% of the unknowns (and fewer than 4 cells), probing
// is unproductive and stops at once instead of burning the budget.
function fullProbe(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, workLimit: number): boolean {
  for (let round = 0; round < 40; round++) {
    if (WORK >= workLimit) return true;
    const unknownBefore = countUnknown(grid);
    if (unknownBefore === 0) return true;
    let forcedThisRound = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (WORK >= workLimit) return true;
      if (grid[cell] !== UNKNOWN) continue;
      const r = Math.floor(cell / width);
      const c = cell % width;
      let bad1 = false;
      let bad0 = false;
      for (const val of [1, 0]) {
        const trial = Int8Array.from(grid);
        trial[cell] = val;
        if (!propagate(trial, width, height, rows, cols, { rows: [r], cols: [c] })) {
          if (val === 1) bad1 = true; else bad0 = true;
        }
      }
      if (bad1 && bad0) return false;
      if (bad1) { grid[cell] = 0; forcedThisRound++; propagate(grid, width, height, rows, cols, { rows: [r], cols: [c] }); }
      else if (bad0) { grid[cell] = 1; forcedThisRound++; propagate(grid, width, height, rows, cols, { rows: [r], cols: [c] }); }
    }
    if (forcedThisRound === 0) return true;
    if (forcedThisRound < Math.max(4, Math.floor(unknownBefore * 0.005))) return true;
    if (isSolved(grid)) return true;
  }
  return true;
}

// ---- Limited probing (inside the search) ----
// Tries the most constrained unknown cells both ways with
// propagation only; if one value contradicts, the other is forced.
// Kept small (few candidates, few rounds): it is a per-node cost,
// and the line branching below does the heavy lifting.
function probe(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, workLimit: number, strong = false): boolean {
  // Strong probing (many candidates, many rounds) is what cracks the
  // puzzles line branching wanders on; it is too costly to run at
  // every node of the line-branching pass, so that pass uses the
  // weak version and the cell-branching pass uses the strong one.
  const maxRounds = strong ? 30 : 6;
  const maxCands = strong ? 16 : 6;
  for (let round = 0; round < maxRounds; round++) {
    if (WORK >= workLimit) return true;
    const rowUnk = new Int16Array(height);
    const colUnk = new Int16Array(width);
    const cands: number[] = [];
    for (let r = 0; r < height; r++) for (let c = 0; c < width; c++) {
      if (grid[r * width + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; cands.push(r * width + c); }
    }
    if (cands.length === 0) return true;
    cands.sort((a, b) => (rowUnk[Math.floor(a / width)] + colUnk[a % width]) - (rowUnk[Math.floor(b / width)] + colUnk[b % width]));
    let forced: number | null = null;
    let forcedCell = -1;
    for (const cell of cands.slice(0, maxCands)) {
      if (WORK >= workLimit) return true;
      let bad1 = false;
      let bad0 = false;
      for (const val of [1, 0]) {
        const trial = Int8Array.from(grid);
        trial[cell] = val;
        if (!propagate(trial, width, height, rows, cols, { rows: [Math.floor(cell / width)], cols: [cell % width] })) {
          if (val === 1) bad1 = true; else bad0 = true;
        }
      }
      if (bad1 && bad0) return false;
      if (bad1) { forced = 0; forcedCell = cell; break; }
      if (bad0) { forced = 1; forcedCell = cell; break; }
    }
    if (forced === null) return true;
    grid[forcedCell] = forced;
    if (!propagate(grid, width, height, rows, cols, { rows: [Math.floor(forcedCell / width)], cols: [forcedCell % width] })) return false;
  }
  return true;
}

// ---- Lookahead branch-cell choice (fallback when every line has
// many placements): trial-propagate the most constrained candidate
// cells both ways and branch on the one that constrains the most.
interface BranchChoice {
  outOfWork: boolean;
  cell: number;
  order: number[];
  forcedCell?: number;
  forcedVal?: number;
}

function chooseBranchCell(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, workLimit: number): BranchChoice | null {
  const rowUnk = new Int16Array(height);
  const colUnk = new Int16Array(width);
  let unknown = 0;
  for (let r = 0; r < height; r++) for (let c = 0; c < width; c++) {
    if (grid[r * width + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; unknown++; }
  }
  if (unknown === 0) return null;
  const cands: number[] = [];
  for (let r = 0; r < height; r++) for (let c = 0; c < width; c++) {
    if (grid[r * width + c] === UNKNOWN) cands.push(r * width + c);
  }
  cands.sort((a, b) => (rowUnk[Math.floor(a / width)] + colUnk[a % width]) - (rowUnk[Math.floor(b / width)] + colUnk[b % width]));
  let bestCell = -1;
  let bestMin = -1;
  let bestOrder: number[] = [1, 0];
  for (const cell of cands.slice(0, 8)) {
    if (WORK >= workLimit) return { outOfWork: true, cell: -1, order: [1, 0] };
    const forcedByVal: (number | null)[] = [null, null];
    for (const val of [1, 0]) {
      const trial = Int8Array.from(grid);
      trial[cell] = val;
      if (propagate(trial, width, height, rows, cols, { rows: [Math.floor(cell / width)], cols: [cell % width] })) forcedByVal[val] = unknown - countUnknown(trial);
    }
    if (forcedByVal[1] === null && forcedByVal[0] === null) return null;
    if (forcedByVal[1] === null) return { outOfWork: false, cell: -1, order: [1, 0], forcedCell: cell, forcedVal: 0 };
    if (forcedByVal[0] === null) return { outOfWork: false, cell: -1, order: [1, 0], forcedCell: cell, forcedVal: 1 };
    const minF = Math.min(forcedByVal[1]!, forcedByVal[0]!);
    if (minF > bestMin) {
      bestMin = minF;
      bestCell = cell;
      bestOrder = forcedByVal[1]! >= forcedByVal[0]! ? [1, 0] : [0, 1];
    }
  }
  if (bestCell < 0) return null;
  return { outOfWork: false, cell: bestCell, order: bestOrder };
}

interface SearchState { nodes: number; workLimit: number; allowLineBranch: boolean }

// Branch on a whole line when its surviving placements are few:
// fixing a line at once prunes far harder than fixing one cell.
const LINE_BRANCH_MAX = 64;
const COUNT_CAP = 512;

function search(grid: Int8Array, width: number, height: number, rows: Clues, cols: Clues, st: SearchState, seed?: { rows?: number[]; cols?: number[] }): Int8Array | null {
  if (WORK >= st.workLimit) return null;
  if (!propagate(grid, width, height, rows, cols, seed)) return null;
  if (isSolved(grid)) return grid;
  st.nodes++;
  WORK++;
  // The most constrained line decides the next step.
  const best = bestLine(grid, width, height, rows, cols, COUNT_CAP, st.workLimit);
  if (best === null) {
    // bestLine returns null both when no line has unknowns (the grid
    // really is solved) and when the work allowance ran out before it
    // scanned a line with unknowns. Only the first case is a
    // solution: returning the grid in the second case would hand back
    // a half-filled grid as if it were solved.
    return isSolved(grid) ? grid : null;
  }
  if (best.count === 0) return null;
  if (best.count === 1) {
    // A line with a unique placement is forced, not a branch: apply
    // it directly, whichever strategy this pass uses.
    const line = readLine(grid, width, height, best.isRow, best.idx);
    const clue = best.isRow ? rows[best.idx] : cols[best.idx];
    const placements = enumPlacements(line, clue, 1);
    if (placements === null || placements.length !== 1) return null;
    const p = placements[0];
    const len = best.isRow ? width : height;
    for (let i = 0; i < len; i++) {
      grid[best.isRow ? best.idx * width + i : i * width + best.idx] = p[i];
    }
    const allRows = Array.from({ length: height }, (_, i) => i);
    const allCols = Array.from({ length: width }, (_, i) => i);
    const branchSeed = best.isRow ? { rows: [best.idx], cols: allCols } : { rows: allRows, cols: [best.idx] };
    return search(grid, width, height, rows, cols, st, branchSeed);
  }
  if (st.allowLineBranch && best.count <= LINE_BRANCH_MAX) {
    const line = readLine(grid, width, height, best.isRow, best.idx);
    const clue = best.isRow ? rows[best.idx] : cols[best.idx];
    const placements = enumPlacements(line, clue, LINE_BRANCH_MAX);
    if (placements === null) return null; // more placements than the cap: inconsistent count, give up this branch
    if (placements.length === 0) return null;
    const len = best.isRow ? width : height;
    for (const p of placements) {
      if (WORK >= st.workLimit) return null;
      const trial = Int8Array.from(grid);
      for (let i = 0; i < len; i++) {
        trial[best.isRow ? best.idx * width + i : i * width + best.idx] = p[i];
      }
      const allRows = Array.from({ length: height }, (_, i) => i);
      const allCols = Array.from({ length: width }, (_, i) => i);
      const branchSeed = best.isRow ? { rows: [best.idx], cols: allCols } : { rows: allRows, cols: [best.idx] };
      const res = search(trial, width, height, rows, cols, st, branchSeed);
      if (res) return res;
      if (WORK >= st.workLimit) return null;
    }
    return null;
  }
  // Every line still has many placements: probe a little, then fall
  // back to branching on one cell picked by lookahead.
  if (!probe(grid, width, height, rows, cols, st.workLimit, !st.allowLineBranch)) return null;
  if (WORK >= st.workLimit) return null;
  if (isSolved(grid)) return grid;
  const bc = chooseBranchCell(grid, width, height, rows, cols, st.workLimit);
  if (!bc || bc.outOfWork || WORK >= st.workLimit) return null;
  if (bc.forcedCell !== undefined) {
    grid[bc.forcedCell] = bc.forcedVal!;
    const cellSeed = { rows: [Math.floor(bc.forcedCell / width)], cols: [bc.forcedCell % width] };
    if (!propagate(grid, width, height, rows, cols, cellSeed)) return null;
    return search(grid, width, height, rows, cols, st, cellSeed);
  }
  for (const val of bc.order) {
    st.nodes++;
    if (WORK >= st.workLimit) return null;
    const trial = Int8Array.from(grid);
    trial[bc.cell] = val;
    const res = search(trial, width, height, rows, cols, st, { rows: [Math.floor(bc.cell / width)], cols: [bc.cell % width] });
    if (res) return res;
    if (WORK >= st.workLimit) return null;
  }
  return null;
}

// One puzzle, one work slice (absolute WORK units). Stages, in
// order: line propagation, full probing, line-branch search, then
// cell-branch search. Each stage gets a share of the slice, counted
// from the work spent so far, so work a stage does not use flows
// into the next. When the slice is spent the puzzle is left at its
// best-effort propagated grid, which is always a valid answer file.
function solveOne(rows: Clues, cols: Clues, width: number, height: number, slice: number): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(width * height).fill(UNKNOWN);
  const endWork = WORK + slice;
  if (!propagate(grid, width, height, rows, cols)) {
    const partial = new Int8Array(width * height).fill(UNKNOWN);
    propagate(partial, width, height, rows, cols);
    return { grid: partial, solved: false };
  }
  if (isSolved(grid)) return { grid, solved: true };
  const probeLimit = Math.min(endWork, WORK + Math.floor(slice * 0.75));
  if (!fullProbe(grid, width, height, rows, cols, probeLimit)) {
    const partial = new Int8Array(width * height).fill(UNKNOWN);
    propagate(partial, width, height, rows, cols);
    return { grid: partial, solved: false };
  }
  if (isSolved(grid)) return { grid, solved: true };
  const s1Limit = Math.min(endWork, WORK + Math.floor(slice * 0.15));
  const st1: SearchState = { nodes: 0, workLimit: s1Limit, allowLineBranch: true };
  const res1 = search(grid, width, height, rows, cols, st1);
  if (res1) return { grid: res1, solved: true };
  const st2: SearchState = { nodes: 0, workLimit: endWork, allowLineBranch: false };
  const res2 = search(grid, width, height, rows, cols, st2);
  if (res2) return { grid: res2, solved: true };
  const partial = new Int8Array(width * height).fill(UNKNOWN);
  propagate(partial, width, height, rows, cols);
  return { grid: partial, solved: false };
}

function solveAndWrite(id: string, inFile: string, outDir: string, slice: number): boolean {
  try {
    const { width, height, rows, cols } = parsePuzzle(readFileSync(inFile, "utf8"));
    const w0 = WORK;
    const { grid, solved } = solveOne(rows, cols, width, height, slice);
    const clean = Int8Array.from(grid, (v) => (v === UNKNOWN ? 0 : v));
    const got = cluesFromGrid(clean, width, height);
    const verified = solved && cluesEqual(got.rows, rows) && cluesEqual(got.cols, cols);
    const lines: string[] = [];
    for (let r = 0; r < height; r++) {
      let line = "";
      for (let c = 0; c < width; c++) line += grid[r * width + c] === 1 ? "#" : ".";
      lines.push(line);
    }
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), lines.join("\n") + "\n", "utf8");
    console.error(`${id}: ${width}x${height} work=${WORK - w0} solved=${solved} verified=${verified}`);
    return verified;
  } catch (e) {
    console.error(`${id}: error ${(e as Error).message}`);
    try {
      const { width, height } = parsePuzzle(readFileSync(inFile, "utf8"));
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, "solution.txt"), Array.from({ length: height }, () => ".".repeat(width)).join("\n") + "\n", "utf8");
    } catch { /* ignore */ }
    return false;
  }
}

function main(): number {
  // The grader runs `node /bot/main.ts` with MAKEFUN_INPUT_DIR and
  // MAKEFUN_OUTPUT_DIR in the environment (both /input and /output);
  // argv and the plain INPUT_DIR/OUTPUT_DIR names are accepted too.
  const inputDir = process.argv[2] || process.env.MAKEFUN_INPUT_DIR || process.env.INPUT_DIR || "/input";
  const outputDir = process.argv[3] || process.env.MAKEFUN_OUTPUT_DIR || process.env.OUTPUT_DIR || "/output";

  let ids: string[] = [];
  if (existsSync(join(inputDir, "puzzle.txt"))) {
    ids = ["."];
  } else {
    ids = readdirSync(inputDir, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .map((e) => e.name)
      .sort();
  }
  if (ids.length === 0) { console.error("no puzzles found in " + inputDir); return 2; }

  const inFileFor = (id: string): string => id === "." ? join(inputDir, "puzzle.txt") : join(inputDir, id, "puzzle.txt");
  const outDirFor = (id: string): string => id === "." ? outputDir : join(outputDir, id);

  // One work budget for the whole set: each puzzle gets the same
  // fixed slice, and the total is capped, so the run finishes well
  // inside the 60 s wall on one CPU. The easy puzzles (which solve in
  // a few hundred units) leave almost all of it unused; the hard
  // 60-70 puzzles spend their slice and stop. Calibrated on the
  // practice set: the whole run uses roughly 500k units in ~14 s
  // locally. A fixed slice (rather than an equal share of what is
  // left) matters because the 44x43 puzzle needs ~75k units of
  // probing to crack, far more than an equal share would give it
  // when six puzzles still remain.
  const WORK_TOTAL = 500_000;
  const SLICE = 120_000;
  const verified: boolean[] = new Array(ids.length).fill(false);
  for (let k = 0; k < ids.length; k++) {
    const slice = Math.max(0, Math.min(SLICE, WORK_TOTAL - WORK));
    verified[k] = solveAndWrite(ids[k], inFileFor(ids[k]), outDirFor(ids[k]), slice);
  }
  const solvedCount = verified.filter(Boolean).length;
  console.error(`done: ${solvedCount}/${ids.length} verified, work=${WORK}`);
  // Exit 0 whenever the run produced answer files: the grader fails
  // any other exit code, and an unsolved puzzle is scored 0, not a
  // failed run. Only a run that found no puzzles at all is an error.
  return 0;
}

process.exit(main());
