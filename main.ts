// Nonogram solver.
//
// Method: exact line solving by dynamic programming, constraint propagation
// to a fixed point, cell probing (try a cell both ways; a value that
// contradicts is ruled out), and depth-first search that branches on whole
// line placements (the line with the fewest consistent placements first).
// Deterministic by construction: every limit is counted in work units
// (line solves), never in wall-clock time, and every iteration order is
// fixed, so two runs write identical bytes.
//
// Usage: node main.ts
//   reads  $MAKEFUN_INPUT_DIR (default /input)/<id>/puzzle.txt
//   writes $MAKEFUN_OUTPUT_DIR (default /output)/<id>/solution.txt
// puzzle.txt: "<width> <height>", then one line of block lengths per row,
// then one per column; an empty clue is "0". solution.txt: one line per
// row of '#' (filled) and '.' (empty).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- parsing

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Does a fully known line match its clue? No allocation.
function lineMatches(cells, len, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (cells[i] === FILLED) run++;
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

// ------------------------------------------------------------ line solver
//
// solveLine(cells, clue, out): exact. Writes into out every cell that all
// placements consistent with the clue agree on, and returns false when no
// placement fits. Two dynamic programs: fwd[j][i] says the first j blocks
// fit in the prefix [0, i); bwd[j][i] says blocks j..k-1 fit in [i, L).

function solveLine(cells, clue, out, S) {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = S.fwd;
  const bwd = S.bwd;
  const preE = S.preE;
  const preF = S.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
  }

  // Boundary cells the DP reads but never writes: fwd[j][0] for j >= 1 and
  // bwd[j][L] for j < k must be 0 (no blocks fit in an empty prefix or
  // suffix). The shared scratch can hold stale 1s here from a previous
  // call with a different line length (rows vs columns), so set them on
  // every call; countPlacements writes its ways[base + 0] = 0 each call
  // and does not have this problem.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;

  for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && preE[i] - preE[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && preE[e] - preE[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = S.canEmpty;
  canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = S.fillMark;
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (preE[s + len] - preE[s] !== 0) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] === 1;
      else right = e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canE = canEmpty[c] === 1;
    if (!canFill && !canE) return false;
    out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of a line consistent with its known cells, capped
// at cap + 1 (so a huge count costs no more than a small one to learn).
function countPlacements(cells, clue, cap, S) {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const ways = S.ways;
  const preE = S.preE;
  const preF = S.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) ways[i] = preF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i >= 1 && cells[i - 1] !== FILLED) {
        v = ways[base + i - 1];
        if (v > cap) v = cap + 1;
      }
      const s = i - len;
      if (s >= 0 && preE[i] - preE[s] === 0) {
        let add = 0;
        if (j === 1) add = ways[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) add = ways[prev + s - 1];
        v += add;
        if (v > cap) v = cap + 1;
      }
      ways[base + i] = v;
    }
  }
  return ways[k * W1 + L];
}

// Enumerate the placements of a line (at most cap of them) as full lines of
// FILLED/EMPTY. Returns { list, complete }: complete is false when the cap
// cut the enumeration short.
function enumeratePlacements(cells, clue, cap, S) {
  const L = cells.length;
  const k = clue.length;
  const list = [];
  const line = S.enumLine;
  const minStart = S.minStart;
  minStart[0] = 0;
  for (let j = 0; j < k; j++) minStart[j + 1] = minStart[j] + clue[j] + 1;
  const rec = (j, pos) => {
    if (list.length > cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (cells[i] === FILLED) return;
        line[i] = EMPTY;
      }
      list.push(line.slice());
      return;
    }
    const len = clue[j];
    const last = L - (minStart[k] - minStart[j + 1]) - len;
    for (let s = pos; s <= last; s++) {
      let bad = false;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) {
          bad = true;
          break;
        }
        line[i] = EMPTY;
      }
      if (bad) break;
      for (let i = s; i < s + len; i++) {
        if (cells[i] === EMPTY) {
          bad = true;
          break;
        }
        line[i] = FILLED;
      }
      if (bad) continue;
      if (j + 1 < k) {
        if (s + len >= L || cells[s + len] === FILLED) continue;
        line[s + len] = EMPTY;
      }
      rec(j + 1, s + len + 1);
      if (list.length > cap) return;
    }
  };
  rec(0, 0);
  return { list, complete: list.length <= cap };
}

// ------------------------------------------------------------- propagation

// One fixed-point pass over the dirty lines. Returns 'solved', 'stuck' or
// 'contradiction'. budget: { work, limit }; a solveLine call costs 1.
// With seedRow/seedCol given, only that row and column start dirty: the
// rest of the grid is already at a fixed point, so a one-cell trial only
// re-solves what that cell can affect.
function propagate(p, grid, budget, S, seedRow = -1, seedCol = -1) {
  const W = p.width;
  const H = p.height;
  const rowDirty = S.rowDirty;
  const colDirty = S.colDirty;
  if (seedRow >= 0) {
    rowDirty.fill(0);
    colDirty.fill(0);
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  const rowBuf = S.rowBuf;
  const rowOut = S.rowOut;
  const colBuf = S.colBuf;
  const colOut = S.colOut;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, W, p.rows[y])) return 'contradiction';
        continue;
      }
      if (++budget.work > budget.limit) return 'stuck';
      // The scratch buffers are sized for the largest line in the whole
      // set; solveLine takes its length from cells.length, so hand it a
      // view of exactly this row's width (same for columns below).
      if (!solveLine(rowBuf.subarray(0, W), p.rows[y], rowOut.subarray(0, W), S))
        return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colBuf, H, p.cols[x])) return 'contradiction';
        continue;
      }
      if (++budget.work > budget.limit) return 'stuck';
      if (!solveLine(colBuf.subarray(0, H), p.cols[x], colOut.subarray(0, H), S))
        return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function verify(p, grid) {
  const W = p.width;
  const H = p.height;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!lineMatches(line, W, p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!lineMatches(line, H, p.cols[x])) return false;
  }
  return true;
}

// ----------------------------------------------------------------- probing
//
// One probing pass: every unknown cell is tried filled and empty (each on
// a copy, propagated). A value that contradicts is ruled out, so the other
// is forced; cells both trials agree on are forced too. A trial that
// solves the puzzle ends the search at once. Returns { status, changed }.

function probePass(p, grid, budget, S) {
  const W = p.width;
  const H = p.height;
  const N = W * H;
  let changed = false;
  for (let cell = 0; cell < N; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (budget.work > budget.limit) return { status: 'stuck', changed };
    const a = grid.slice();
    a[cell] = FILLED;
    const ra = propagate(p, a, budget, S, (cell / W) | 0, cell % W);
    if (budget.work > budget.limit) return { status: 'stuck', changed };
    if (ra === 'solved') {
      grid.set(a);
      return { status: 'solved', changed: true };
    }
    const b = grid.slice();
    b[cell] = EMPTY;
    const rb = propagate(p, b, budget, S, (cell / W) | 0, cell % W);
    if (budget.work > budget.limit) return { status: 'stuck', changed };
    if (rb === 'solved') {
      grid.set(b);
      return { status: 'solved', changed: true };
    }
    if (ra === 'contradiction' && rb === 'contradiction') return { status: 'contradiction', changed };
    if (ra === 'contradiction') {
      grid.set(b);
      changed = true;
    } else if (rb === 'contradiction') {
      grid.set(a);
      changed = true;
    } else {
      let any = false;
      for (let i = 0; i < N; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i];
          any = true;
        }
      }
      if (any) {
        changed = true;
        const r = propagate(p, grid, budget, S);
        if (r === 'solved') return { status: 'solved', changed: true };
        if (r === 'contradiction') return { status: 'contradiction', changed };
        if (budget.work > budget.limit) return { status: 'stuck', changed };
      }
    }
  }
  return { status: 'stuck', changed };
}

// Probe to a fixed point (passes until one sets nothing). The caller caps
// the work through budget.limit; a pass cut short by the budget returns
// 'stuck' with changed as it stands.
function probe(p, grid, budget, S) {
  for (;;) {
    const { status, changed } = probePass(p, grid, budget, S);
    if (status !== 'stuck') return status;
    if (!changed) return 'stuck';
    if (budget.work > budget.limit) return 'stuck';
  }
}

// ------------------------------------------------------------------ search

const BRANCH_CAP = 32;

function search(p, grid, budget, S, depth, probeDeep) {
  const status = propagate(p, grid, budget, S);
  if (budget.work > budget.limit) return null;
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;

  // Probing after a branch is what cracks the small puzzles (a branch
  // fixes a line, probing cascades from it). On the big puzzles probing
  // fills almost nothing, so there it runs only at the root: a full pass
  // per search node would eat the whole budget for nothing.
  if (probeDeep && depth <= 1) {
    const ps = probe(p, grid, budget, S);
    if (budget.work > budget.limit) return null;
    if (ps === 'contradiction') return null;
    if (ps === 'solved') return grid;
    // Probing may have settled the puzzle or narrowed it; re-check.
    const st2 = propagate(p, grid, budget, S);
    if (budget.work > budget.limit) return null;
    if (st2 === 'contradiction') return null;
    if (st2 === 'solved') return grid;
  }

  const W = p.width;
  const H = p.height;
  // Branch on the undecided line with the fewest consistent placements.
  let bestKind = -1; // 0 = row, 1 = column
  let bestIndex = -1;
  let bestCount = Infinity;
  const lineBuf = S.lineBuf;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      lineBuf[x] = grid[y * W + x];
      if (lineBuf[x] === UNKNOWN) unknown++;
    }
    if (unknown === 0 || unknown > 28) continue;
    budget.work += 1;
    if (budget.work > budget.limit) return null;
    const n = countPlacements(lineBuf.subarray(0, W), p.rows[y], BRANCH_CAP, S);
    if (n >= 2 && n < bestCount) {
      bestCount = n;
      bestKind = 0;
      bestIndex = y;
      if (n === 2) break;
    }
  }
  if ((bestKind < 0 || bestCount > BRANCH_CAP) && bestCount !== 2) {
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0 || unknown > 28) continue;
      budget.work += 1;
      if (budget.work > budget.limit) return null;
      const n = countPlacements(lineBuf.subarray(0, H), p.cols[x], BRANCH_CAP, S);
      if (n >= 2 && n < bestCount) {
        bestCount = n;
        bestKind = 1;
        bestIndex = x;
        if (n === 2) break;
      }
    }
  }

  if (bestKind >= 0 && bestCount <= BRANCH_CAP) {
    const isRow = bestKind === 0;
    const L = isRow ? W : H;
    const clue = isRow ? p.rows[bestIndex] : p.cols[bestIndex];
    for (let i = 0; i < L; i++) {
      lineBuf[i] = isRow ? grid[bestIndex * W + i] : grid[i * W + bestIndex];
    }
    budget.work += 3;
    const { list, complete } = enumeratePlacements(lineBuf.subarray(0, L), clue, BRANCH_CAP, S);
    if (complete) {
      for (const pl of list) {
        const g = grid.slice();
        if (isRow) {
          for (let x = 0; x < W; x++) g[bestIndex * W + x] = pl[x];
        } else {
          for (let y = 0; y < H; y++) g[y * W + bestIndex] = pl[y];
        }
        const r = search(p, g, budget, S, depth + 1, probeDeep);
        if (r) return r;
        if (budget.work > budget.limit) return null;
      }
      return null;
    }
    // Enumeration was cut short: fall through to single-cell branching.
  }

  // Fallback: branch on the first unknown cell of the line with the fewest
  // unknown cells (row or column).
  let cell = -1;
  let fewest = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < fewest) {
      fewest = n;
      cell = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < fewest) {
      fewest = n;
      cell = first;
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = search(p, g, budget, S, depth + 1, probeDeep);
    if (r) return r;
    if (budget.work > budget.limit) return null;
  }
  return null;
}

// -------------------------------------------------------------------- main

function makeScratch(maxLine, maxBlocks) {
  const L = maxLine;
  return {
    fwd: new Uint8Array((maxBlocks + 1) * (L + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (L + 2)),
    preE: new Int32Array(L + 1),
    preF: new Int32Array(L + 1),
    canEmpty: new Uint8Array(L),
    fillMark: new Int32Array(L + 1),
    ways: new Float64Array((maxBlocks + 1) * (L + 1)),
    enumLine: new Int8Array(L),
    minStart: new Int32Array(maxBlocks + 1),
    lineBuf: new Int8Array(L),
    rowDirty: new Uint8Array(512),
    colDirty: new Uint8Array(512),
    rowBuf: new Int8Array(L),
    rowOut: new Int8Array(L),
    colBuf: new Int8Array(L),
    colOut: new Int8Array(L),
  };
}

function solvePuzzle(p, budget, S) {
  const grid = new Int8Array(p.width * p.height);
  // Small puzzles are the ones probing cracks; the 40-50 and 60-70 tiers
  // give probing almost nothing back, so probing stays shallow there.
  const probeDeep = p.width * p.height <= 1200;
  const solved = search(p, grid, budget, S, 0, probeDeep);
  return solved || grid;
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Easiest first, so cheap wins are banked before the hard ones.
  puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);

  // One work budget for the whole set, counted in line solves. No clock is
  // read anywhere, so the run is reproducible. Each puzzle gets a slice
  // proportional to its area (so one hard puzzle cannot starve the rest),
  // and whatever it does not spend rolls over to the next.
  const totalArea = puzzles.reduce((a, { p }) => a + p.width * p.height, 0);
  let remaining = 1000000;
  for (const { id, p } of puzzles) {
    const share = Math.max(
      20000,
      Math.floor((remaining * p.width * p.height) / totalArea) * 2,
    );
    const budget = { work: 0, limit: Math.min(remaining, share, 150000) };
    const Sp = makeScratch(
      Math.max(p.width, p.height),
      Math.max(...[...p.rows, ...p.cols].map((c) => c.length)),
    );
    const grid = solvePuzzle(p, budget, Sp);
    remaining -= budget.work;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
    // Never break out early: every instance must be answered (even as an
    // all-'.' grid) or the entry ranks below every passing entry and takes
    // no reward. With no work left the budget limit is <= 0, so the solver
    // returns the unfilled grid at once and the file is still written for
    // every remaining puzzle.
  }
}

export {
  parsePuzzle,
  solveLine,
  countPlacements,
  enumeratePlacements,
  propagate,
  probe,
  probePass,
  search,
  verify,
  makeScratch,
  UNKNOWN,
  FILLED,
  EMPTY,
};

if (process.argv[1] && process.argv[1].endsWith('main.ts')) main();
