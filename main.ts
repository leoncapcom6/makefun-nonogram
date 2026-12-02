// Nonogram solver, written from scratch for make.fun nonogram-solver-01.
//
// Strategy
//   1. Exact line solver: for each row/column a dynamic program over the clue
//      blocks computes, for every cell, whether it can be filled and whether it
//      can be empty in some placement consistent with the known cells. Cells
//      forced one way in every placement are settled.
//   2. Propagation: dirty lines are re-solved from a queue until a fixed point.
//   3. Probing: at the root every unknown cell is tried both ways; a value that
//      contradicts is ruled out and the other is fixed. Probing repeats until
//      nothing moves. Shallow probing (the branching line only) also runs at
//      shallow search nodes.
//   4. Depth-first search: branch on the most-constrained line (fewest unknown
//      cells), on its most-balanced cell, trying the majority value first.
//      Placement counts (exact in floating point, no cap needed) pick the cell.
//
// Determinism: every limit is counted in line solves, never the clock. The
// program reads no clock, no randomness and no environment beyond the input and
// output directory overrides the starter used. Two runs write byte-identical
// output. When the search budget runs out, the best consistent partial grid
// seen so far is written (unknown cells as '.'), so every instance is always
// answered in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const dims = lines[0].trim().split(/\s+/).map(Number);
  const width = dims[0];
  const height = dims[1];
  const clue = (l) => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver (one row or column against its clue).
//
// Three boolean tables over (blocks placed, position):
//   pre[k][i]  -- the first k blocks fit inside cells [0, i)
//   preC[k][i] -- the first k blocks fit inside [0, i) and cell i-1 is not
//                 filled, so a block may start at i
//   suf[k][i]  -- blocks k..m-1 fit inside cells [i, n)
// A cell can be empty when some k splits the line around it; it can be filled
// when some block k can start at s covering it, with a closed prefix before s
// and a fitting suffix after the block. Cells with only one possibility are
// forced. `cells` is mutated in place; returns -1 on contradiction, else the
// number of cells newly settled.
// ---------------------------------------------------------------------------

class LineSolver {
  constructor(maxN) {
    this.n1 = maxN + 1;
    this.maxM = Math.floor((maxN + 1) / 2) + 1;
    const sz = this.maxM * this.n1;
    this.pre = new Uint8Array(sz);
    this.preC = new Uint8Array(sz);
    this.suf = new Uint8Array(sz);
    this.fillPref = new Int32Array(this.n1);
    this.emptyPref = new Int32Array(this.n1);
    this.placePref = new Int32Array(sz);
    this.possF = new Uint8Array(maxN);
    this.possE = new Uint8Array(maxN);
    // Placement-count tables for branching (exact in float64, no cap).
    this.cnt = new Float64Array(sz);
    this.sufCnt = new Float64Array(sz);
    this.emptyCnt = new Float64Array(maxN);
  }

  solve(cells, clue, n) {
    const m = clue.length;
    const W = n + 1;
    const { pre, preC, suf, fillPref, emptyPref, possF, possE, placePref } = this;
    for (let i = 0; i < n; i++) {
      fillPref[i + 1] = fillPref[i] + (cells[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    }

    // One ascending pass computes both prefix tables: pre[k][i] (first k
    // blocks fit in [0, i)) and preC[k][i] (same, with cell i-1 not filled,
    // so a block may start at i).
    for (let i = 0; i <= n; i++) pre[i] = fillPref[i] === 0 ? 1 : 0;
    for (let i = 0; i <= n; i++) preC[i] = fillPref[i] === 0 ? 1 : 0;
    for (let k = 1; k <= m; k++) {
      const c = clue[k - 1];
      const row = k * W;
      const prev = (k - 1) * W;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && cells[i - 1] !== FILLED && pre[row + i - 1]) v = 1;
        else if (i - c >= 0 && emptyPref[i] - emptyPref[i - c] === 0) {
          if (i - c === 0) v = k === 1 ? 1 : 0;
          else if (cells[i - c - 1] !== FILLED && pre[prev + i - c - 1]) v = 1;
        }
        pre[row + i] = v;
        let w = 0;
        if (i > 0 && cells[i - 1] !== FILLED && preC[row + i - 1]) w = 1;
        else if (i >= 1) {
          const s = i - 1 - c;
          if (s >= 0 && cells[i - 1] !== FILLED && emptyPref[i - 1] - emptyPref[s] === 0) w = preC[prev + s];
        }
        preC[row + i] = w;
      }
    }
    if (!pre[m * W + n]) return -1;

    // One descending pass computes suf[k][i] (blocks k..m-1 fit in [i, n))
    // and accumulates, as each suf row lands, both possibility arrays:
    // possE[j] (some split k leaves j empty) and possF[j] (some placement
    // of some block covers j, read off prefix sums of viable starts).
    possE.fill(0);
    possF.fill(0);
    const lastRow = m * W;
    for (let i = 0; i <= n; i++) suf[lastRow + i] = fillPref[n] - fillPref[i] === 0 ? 1 : 0;
    for (let j = 0; j < n; j++) {
      if (pre[lastRow + j] && suf[lastRow + j + 1]) possE[j] = 1;
    }
    for (let k = m - 1; k >= 0; k--) {
      const c = clue[k];
      const row = k * W;
      const next = (k + 1) * W;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && cells[i] !== FILLED && suf[row + i + 1]) v = 1;
        else if (i + c <= n && emptyPref[i + c] - emptyPref[i] === 0) {
          if (i + c === n) v = k + 1 === m ? 1 : 0;
          else if (cells[i + c] !== FILLED && suf[next + i + c + 1]) v = 1;
        }
        suf[row + i] = v;
      }
      for (let j = 0; j < n; j++) {
        if (pre[row + j] && suf[row + j + 1]) possE[j] = 1;
      }
      // Viable starts of block k: closed prefix, no EMPTY in the block,
      // separator after it (or the line's end), fitting suffix.
      placePref[row] = 0;
      for (let s = 0; s <= n - c; s++) {
        let ok = 0;
        if (preC[row + s] && emptyPref[s + c] - emptyPref[s] === 0) {
          if (s + c === n) ok = k + 1 === m ? 1 : 0;
          else if (cells[s + c] !== FILLED && suf[next + s + c + 1]) ok = 1;
        }
        placePref[row + s + 1] = placePref[row + s] + ok;
      }
      for (let j = 0; j < n; j++) {
        const lo = j - c + 1 < 0 ? 0 : j - c + 1;
        const hi = j < n - c ? j : n - c;
        if (lo <= hi && placePref[row + hi + 1] - placePref[row + lo] > 0) possF[j] = 1;
      }
    }

    let changed = 0;
    for (let j = 0; j < n; j++) {
      if (cells[j] !== UNKNOWN) continue;
      if (possF[j] && !possE[j]) {
        cells[j] = FILLED;
        changed++;
      } else if (possE[j] && !possF[j]) {
        cells[j] = EMPTY;
        changed++;
      }
    }
    return changed;
  }

  // Placement counts for one line, for branching: total placements, and for
  // each cell the number of placements leaving it empty (filled = total -
  // empty). Counts are exact in float64; no cap is needed at these sizes.
  cellCounts(cells, clue, n) {
    const m = clue.length;
    const W = n + 1;
    const { cnt, sufCnt, fillPref, emptyPref, emptyCnt } = this;
    for (let i = 0; i < n; i++) {
      fillPref[i + 1] = fillPref[i] + (cells[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    }

    for (let i = 0; i <= n; i++) cnt[i] = fillPref[i] === 0 ? 1 : 0;
    for (let k = 1; k <= m; k++) {
      const c = clue[k - 1];
      const row = k * W;
      const prev = (k - 1) * W;
      for (let i = 0; i <= n; i++) {
        let v = 0;
        if (i > 0 && cells[i - 1] !== FILLED) v += cnt[row + i - 1];
        if (i - c >= 0 && emptyPref[i] - emptyPref[i - c] === 0) {
          if (i - c === 0) {
            if (k === 1) v += 1;
          } else if (cells[i - c - 1] !== FILLED) v += cnt[prev + i - c - 1];
        }
        cnt[row + i] = v;
      }
    }
    for (let i = 0; i <= n; i++) sufCnt[m * W + i] = fillPref[n] - fillPref[i] === 0 ? 1 : 0;
    for (let k = m - 1; k >= 0; k--) {
      const c = clue[k];
      const row = k * W;
      const next = (k + 1) * W;
      for (let i = n; i >= 0; i--) {
        let v = 0;
        if (i < n && cells[i] !== FILLED) v += sufCnt[row + i + 1];
        if (i + c <= n && emptyPref[i + c] - emptyPref[i] === 0) {
          if (i + c === n) {
            if (k + 1 === m) v += 1;
          } else if (cells[i + c] !== FILLED) v += sufCnt[next + i + c + 1];
        }
        sufCnt[row + i] = v;
      }
    }
    const total = cnt[m * W + n];
    emptyCnt.fill(0);
    for (let k = 0; k <= m; k++) {
      const row = k * W;
      for (let j = 0; j < n; j++) emptyCnt[j] += cnt[row + j] * sufCnt[row + j + 1];
    }
    return { total, emptyCnt };
  }
}

// ---------------------------------------------------------------------------
// Whole-puzzle solver: propagation + probing + DFS, work counted in line
// solves against a deterministic per-instance budget.
// ---------------------------------------------------------------------------

const NODE_PROBE_DEPTH = 2;

class Solver {
  constructor(puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.ls = new LineSolver(Math.max(this.W, this.H));
    this.lineBuf = new Int8Array(Math.max(this.W, this.H));
    // Propagation scratch: queue of line ids (0..H-1 rows, H..H+W-1 columns).
    this.queue = new Int32Array(this.W + this.H);
    this.inQueue = new Uint8Array(this.W + this.H);
    this.work = 0;
    this.budget = 0;
    this.best = null;
    this.bestUnknown = Infinity;
  }

  // One line solve against the grid, writing forced cells back. Returns the
  // number of cells newly settled, or -1 on contradiction.
  solveLineInto(grid, isRow, idx) {
    const W = this.W;
    const H = this.H;
    const buf = this.lineBuf;
    if (isRow) {
      const off = idx * W;
      for (let x = 0; x < W; x++) buf[x] = grid[off + x];
      this.work++;
      const changed = this.ls.solve(buf, this.rows[idx], W);
      if (changed < 0) return -1;
      if (changed === 0) return 0;
      let n = 0;
      for (let x = 0; x < W; x++) {
        if (buf[x] !== grid[off + x]) {
          grid[off + x] = buf[x];
          n++;
          const id = H + x;
          if (!this.inQueue[id]) {
            this.inQueue[id] = 1;
            this.queue[this.qTop++] = id;
          }
        }
      }
      return n;
    }
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + idx];
    this.work++;
    const changed = this.ls.solve(buf, this.cols[idx], H);
    if (changed < 0) return -1;
    if (changed === 0) return 0;
    let n = 0;
    for (let y = 0; y < H; y++) {
      if (buf[y] !== grid[y * W + idx]) {
        grid[y * W + idx] = buf[y];
        n++;
        if (!this.inQueue[y]) {
          this.inQueue[y] = 1;
          this.queue[this.qTop++] = y;
        }
      }
    }
    return n;
  }

  // Propagate to a fixed point. `seeds` is the list of line ids to start
  // dirty; when omitted every line starts dirty. A caller that changed one
  // cell in an already-propagated grid seeds only that cell's row and column:
  // nothing else can have become solvable, so a trial costs a few line solves
  // instead of a whole-grid sweep. Returns 'solved' | 'stuck' |
  // 'contradiction'. Keeps the best (fewest-unknown) consistent partial grid
  // seen so far.
  propagate(grid, seeds) {
    const W = this.W;
    const H = this.H;
    this.qTop = 0;
    this.inQueue.fill(0);
    if (seeds) {
      for (const id of seeds) {
        if (!this.inQueue[id]) {
          this.inQueue[id] = 1;
          this.queue[this.qTop++] = id;
        }
      }
    } else {
      for (let i = 0; i < H + W; i++) {
        this.inQueue[i] = 1;
        this.queue[this.qTop++] = i;
      }
    }
    let unknown = 0;
    for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) unknown++;
    while (this.qTop > 0) {
      const id = this.queue[--this.qTop];
      this.inQueue[id] = 0;
      // A queued line always had a cell change since it was last solved, so
      // it must be re-solved even when fully determined: that last change may
      // have broken its clue, and only the line solver can tell.
      const changed = id < H
        ? this.solveLineInto(grid, true, id)
        : this.solveLineInto(grid, false, id - H);
      if (changed < 0) return 'contradiction';
      unknown -= changed;
    }
    if (unknown === 0) return 'solved';
    if (unknown < this.bestUnknown) {
      this.bestUnknown = unknown;
      this.best = grid.slice();
    }
    return 'stuck';
  }

  // Try each cell in `cells` both ways on a copy; a contradicting value is
  // ruled out and the other fixed in `grid`. Each trial seeds propagation
  // with only the tried cell's row and column: `grid` is already at a fixed
  // point, so nothing else can have become solvable. Returns {status, changed}.
  probeCells(grid, cells) {
    const W = this.W;
    const H = this.H;
    let changed = false;
    for (let ci = 0; ci < cells.length; ci++) {
      const cell = cells[ci];
      if (grid[cell] !== UNKNOWN) continue;
      if (this.work >= this.budget) break;
      const seeds = [Math.floor(cell / W), H + (cell % W)];
      for (let v = FILLED; v <= EMPTY; v++) {
        const other = v === FILLED ? EMPTY : FILLED;
        const trial = grid.slice();
        trial[cell] = v;
        const st = this.propagate(trial, seeds);
        if (st === 'contradiction') {
          grid[cell] = other;
          changed = true;
          const st2 = this.propagate(grid, seeds);
          if (st2 === 'solved') return { status: 'solved', changed: true };
          if (st2 === 'contradiction') return { status: 'contradiction', changed: true };
          break;
        }
        if (st === 'solved') {
          grid.set(trial);
          return { status: 'solved', changed: true };
        }
        if (this.work >= this.budget) break;
      }
    }
    return { status: changed ? 'changed' : 'none', changed };
  }

  // Full probing at the root: every unknown cell, both values, repeated
  // passes until a pass fixes nothing.
  probeRoot(grid) {
    for (let pass = 0; pass < 6; pass++) {
      if (this.work >= this.budget) return 'stuck';
      const cells = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      if (cells.length === 0) return 'solved';
      const r = this.probeCells(grid, cells);
      if (r.status === 'solved' || r.status === 'contradiction') return r.status;
      if (!r.changed) return 'stuck';
    }
    return 'stuck';
  }

  // The most-constrained line (fewest unknown cells), its most-balanced
  // unknown cell, and the majority value first.
  chooseBranch(grid) {
    const W = this.W;
    const H = this.H;
    let bestLine = -1; // >=0 row, <0 column (-1-x)
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let u = 0;
      const off = y * W;
      for (let x = 0; x < W; x++) if (grid[off + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestLine = -1 - x;
      }
    }
    const buf = this.lineBuf;
    let cell;
    let clue;
    let len;
    if (bestLine >= 0) {
      const y = bestLine;
      const off = y * W;
      for (let x = 0; x < W; x++) buf[x] = grid[off + x];
      clue = this.rows[y];
      len = W;
      cell = (j) => off + j;
    } else {
      const x = -1 - bestLine;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
      clue = this.cols[x];
      len = H;
      cell = (j) => j * W + x;
    }
    this.work++;
    const { total, emptyCnt } = this.ls.cellCounts(buf, clue, len);
    let pick = -1;
    let pickBalance = -1;
    let pickFilled = 0;
    for (let j = 0; j < len; j++) {
      if (buf[j] !== UNKNOWN) continue;
      const e = emptyCnt[j] > total ? total : emptyCnt[j];
      const f = total - e;
      const balance = f < e ? f : e;
      if (balance > pickBalance) {
        pickBalance = balance;
        pick = j;
        pickFilled = f;
      }
    }
    const filledFirst = pickFilled * 2 >= total;
    return {
      cell: cell(pick),
      order: filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED],
      line: bestLine,
      lineLen: len,
    };
  }

  // Shallow probing at a search node: probe the unknown cells of the chosen
  // branching line only.
  probeBranchLine(grid, branch) {
    const W = this.W;
    const cells = [];
    if (branch.line >= 0) {
      const off = branch.line * W;
      for (let x = 0; x < W; x++) if (grid[off + x] === UNKNOWN) cells.push(off + x);
    } else {
      const x = -1 - branch.line;
      for (let y = 0; y < this.H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    }
    return this.probeCells(grid, cells);
  }

  // Depth-first search. `seedCell` is the cell the caller just set in a grid
  // that was already at a fixed point (-1 at the root call), so propagation
  // seeds only that cell's row and column. Node probing (depth <= 2) leaves
  // the grid at a fixed point too, so no re-propagation is needed after it.
  dfs(grid, depth, seedCell) {
    let st;
    if (seedCell >= 0) {
      st = this.propagate(grid, [Math.floor(seedCell / this.W), this.H + (seedCell % this.W)]);
    } else {
      st = this.propagate(grid);
    }
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (this.work >= this.budget) return null;
    if (depth <= NODE_PROBE_DEPTH) {
      const branch = this.chooseBranch(grid);
      const pr = this.probeBranchLine(grid, branch);
      if (pr.status === 'solved') return grid;
      if (pr.status === 'contradiction') return null;
    }
    if (this.work >= this.budget) return null;
    const branch = this.chooseBranch(grid);
    for (const v of branch.order) {
      const trial = grid.slice();
      trial[branch.cell] = v;
      const res = this.dfs(trial, depth + 1, branch.cell);
      if (res) return res;
      if (this.work >= this.budget) return null;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    this.best = grid.slice();
    this.bestUnknown = this.W * this.H;
    const st = this.propagate(grid);
    if (st === 'solved') return grid;
    if (st === 'stuck') {
      const pr = this.probeRoot(grid);
      if (pr === 'solved') return grid;
      if (pr === 'stuck') {
        const res = this.dfs(grid, 0, -1);
        if (res) return res;
      }
    }
    return this.best;
  }
}

// Work budget in line solves, scaled by puzzle size. The whole set must fit
// the 60 s wall on a slower server machine; the local target is about a
// third of that, so these caps are set from measured local line-solve cost.
function budgetFor(cells) {
  if (cells <= 800) return 80000;
  if (cells <= 2500) return 250000;
  return 50000;
}

function solvePuzzle(puzzle, budget) {
  const solver = new Solver(puzzle);
  solver.budget = budget;
  return { grid: solver.solve(), work: solver.work };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One work pool for the whole set (line solves): the 60 s wall is shared, so
// a hard instance must not eat the time the others need. Each instance gets
// its tier budget or what is left of the pool, whichever is smaller; the
// initial propagation always runs, so every instance is answered.
let pool = 600000;
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.min(budgetFor(puzzle.width * puzzle.height), Math.max(0, pool));
  const { grid, work } = solvePuzzle(puzzle, budget);
  pool -= work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
