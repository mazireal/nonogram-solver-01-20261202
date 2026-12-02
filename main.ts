// Nonogram solver: exact line solving by block-placement DP (forward/backward
// feasibility plus completion counts) to a fixed point, then deterministic
// search with probing. Work is budgeted by line-analysis count, never by the
// clock, so two executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 1e15;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Scratch buffers reused across line analyses (sized on demand).
let scratch = null;
function getScratch(m, n) {
  const need = (m + 1) * (n + 1);
  if (!scratch || scratch.size < need || scratch.w1 < n + 1) {
    scratch = {
      size: need,
      w1: n + 1,
      F: new Uint8Array(need),
      B: new Uint8Array(need),
      CF: new Float64Array(need),
      CB: new Float64Array(need),
      emptyKnown: new Int32Array(n + 1),
      filledKnown: new Int32Array(n + 1),
      canEmpty: new Uint8Array(n),
      diff: new Int32Array(n + 1),
      fdiff: new Float64Array(n + 1),
    };
  }
  return scratch;
}

// Exact analysis of one line. cells: 0 unknown, 1 filled, 2 empty.
// Returns null on contradiction, else {forced, count, frac} where frac[i] is
// the share of completions (capped counts) in which cell i is filled.
function analyzeLine(blocks, cells, n) {
  const m = blocks.length;
  const W1 = n + 1;
  const sc = getScratch(m, n);
  const emptyKnown = sc.emptyKnown;
  const filledKnown = sc.filledKnown;
  emptyKnown[0] = 0;
  filledKnown[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyKnown[i + 1] = emptyKnown[i] + (cells[i] === EMPTY ? 1 : 0);
    filledKnown[i + 1] = filledKnown[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const fits = (k, s) => {
    const L = blocks[k];
    if (s + L > n) return false;
    if (emptyKnown[s + L] - emptyKnown[s] > 0) return false;
    if (s + L < n && cells[s + L] === FILLED) return false;
    return true;
  };
  const after = (k, s) => (s + blocks[k] < n ? s + blocks[k] + 1 : n);

  const F = sc.F;
  const B = sc.B;
  const CF = sc.CF;
  const CB = sc.CB;
  F.fill(0, 0, (m + 1) * W1);
  B.fill(0, 0, (m + 1) * W1);
  CF.fill(0, 0, (m + 1) * W1);
  CB.fill(0, 0, (m + 1) * W1);
  F[0] = 1;
  CF[0] = 1;
  for (let k = 0; k <= m; k++) {
    for (let i = 0; i <= n; i++) {
      if (!F[k * W1 + i]) continue;
      const c = CF[k * W1 + i];
      if (i < n && cells[i] !== FILLED) {
        F[k * W1 + i + 1] = 1;
        CF[k * W1 + i + 1] = Math.min(COUNT_CAP, CF[k * W1 + i + 1] + c);
      }
      if (k < m && fits(k, i)) {
        const nx = after(k, i);
        F[(k + 1) * W1 + nx] = 1;
        CF[(k + 1) * W1 + nx] = Math.min(COUNT_CAP, CF[(k + 1) * W1 + nx] + c);
      }
    }
  }
  for (let i = 0; i <= n; i++) {
    B[m * W1 + i] = filledKnown[n] - filledKnown[i] === 0 ? 1 : 0;
    CB[m * W1 + i] = B[m * W1 + i];
  }
  for (let k = m - 1; k >= 0; k--) {
    for (let i = n; i >= 0; i--) {
      let ok = 0;
      let cnt = 0;
      if (i < n && cells[i] !== FILLED && B[k * W1 + i + 1]) { ok = 1; cnt += CB[k * W1 + i + 1]; }
      if (fits(k, i) && B[(k + 1) * W1 + after(k, i)]) { ok = 1; cnt += CB[(k + 1) * W1 + after(k, i)]; }
      B[k * W1 + i] = ok;
      CB[k * W1 + i] = Math.min(COUNT_CAP, cnt);
    }
  }
  if (!B[0]) return null;
  const count = CF[m * W1 + n];

  const canEmpty = sc.canEmpty;
  const diff = sc.diff;
  const fdiff = sc.fdiff;
  canEmpty.fill(0, 0, n);
  diff.fill(0, 0, W1);
  fdiff.fill(0, 0, W1);
  for (let k = 0; k <= m; k++) {
    for (let i = 0; i < n; i++) {
      if (F[k * W1 + i] && cells[i] !== FILLED && B[k * W1 + i + 1]) canEmpty[i] = 1;
    }
  }
  for (let k = 0; k < m; k++) {
    const L = blocks[k];
    for (let s = 0; s + L <= n; s++) {
      if (!F[k * W1 + s] || !fits(k, s)) continue;
      const nx = after(k, s);
      if (!B[(k + 1) * W1 + nx]) continue;
      diff[s]++;
      diff[s + L]--;
      const ways = CF[k * W1 + s] * CB[(k + 1) * W1 + nx];
      fdiff[s] += ways;
      fdiff[s + L] -= ways;
      if (s + L < n) canEmpty[s + L] = 1;
    }
  }
  const forced = [];
  const frac = new Float64Array(n);
  let run = 0;
  let frun = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    frun += fdiff[i];
    frac[i] = count > 0 ? Math.min(1, frun / count) : 0;
    if (cells[i] !== UNKNOWN) continue;
    const canFill = run > 0;
    if (!canFill && !canEmpty[i]) return null;
    if (canFill && !canEmpty[i]) forced.push([i, FILLED]);
    else if (canEmpty[i] && !canFill) forced.push([i, EMPTY]);
  }
  return { forced, count, frac };
}

// Enumerate completions of a line as full bit arrays (1 filled, 2 empty), capped.
function enumerateLine(blocks, cells, n, cap) {
  const m = blocks.length;
  const out = [];
  const assign = new Int8Array(n);
  const emptyKnown = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyKnown[i + 1] = emptyKnown[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (k, s) => {
    const L = blocks[k];
    if (s + L > n) return false;
    if (emptyKnown[s + L] - emptyKnown[s] > 0) return false;
    if (s + L < n && cells[s + L] === FILLED) return false;
    return true;
  };
  const walk = (k, i) => {
    if (out.length >= cap) return;
    if (k === m) {
      for (let j = i; j < n; j++) {
        if (cells[j] === FILLED) return;
        assign[j] = EMPTY;
      }
      out.push(assign.slice());
      return;
    }
    // place block k at s >= i, with cells[i..s-1] empty
    for (let s = i; s + blocks[k] <= n; s++) {
      if (s > i && cells[s - 1] === FILLED) break;
      if (!fits(k, s)) continue;
      for (let j = i; j < s; j++) assign[j] = EMPTY;
      for (let j = s; j < s + blocks[k]; j++) assign[j] = FILLED;
      const nx = s + blocks[k] < n ? s + blocks[k] + 1 : n;
      if (s + blocks[k] < n) assign[s + blocks[k]] = EMPTY;
      walk(k + 1, nx);
      if (out.length >= cap) return;
    }
  };
  walk(0, 0);
  return out;
}

class Solver {
  constructor(puzzle, budget) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rowClues = puzzle.rows;
    this.colClues = puzzle.cols;
    this.budget = budget;
    this.work = 0;
    this.cells = new Int8Array(Math.max(this.W, this.H));
    this.cache = new Map();
  }

  lineCells(grid, isRow, idx) {
    const n = isRow ? this.W : this.H;
    for (let i = 0; i < n; i++) this.cells[i] = isRow ? grid[idx * this.W + i] : grid[i * this.W + idx];
    return this.cells;
  }

  analyze(grid, isRow, idx) {
    this.work++;
    if (this.work > this.budget) throw new Error('budget');
    const n = isRow ? this.W : this.H;
    const cells = this.lineCells(grid, isRow, idx);
    let key = (isRow ? 'r' : 'c') + idx + ':';
    for (let i = 0; i < n; i++) key += cells[i];
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    const result = analyzeLine(isRow ? this.rowClues[idx] : this.colClues[idx], cells, n);
    if (this.cache.size > 40000) this.cache.clear();
    this.cache.set(key, result);
    return result;
  }

  propagate(grid, seedLines) {
    const total = this.H + this.W;
    const inQueue = new Uint8Array(total);
    const queue = [];
    for (const id of seedLines) {
      if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); }
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      const isRow = id < this.H;
      const idx = isRow ? id : id - this.H;
      const a = this.analyze(grid, isRow, idx);
      if (!a) return 'contradiction';
      for (const [pos, val] of a.forced) {
        const gi = isRow ? idx * this.W + pos : pos * this.W + idx;
        if (grid[gi] === UNKNOWN) {
          grid[gi] = val;
          const other = isRow ? this.H + pos : pos;
          if (!inQueue[other]) { inQueue[other] = 1; queue.push(other); }
        } else if (grid[gi] !== val) {
          return 'contradiction';
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  allLineIds() {
    return Array.from({ length: this.H + this.W }, (_, i) => i);
  }

  chooseBranch(grid) {
    let best = null;
    for (let id = 0; id < this.H + this.W; id++) {
      const isRow = id < this.H;
      const idx = isRow ? id : id - this.H;
      const cells = this.lineCells(grid, isRow, idx);
      const n = isRow ? this.W : this.H;
      let unknowns = 0;
      for (let i = 0; i < n; i++) if (cells[i] === UNKNOWN) unknowns++;
      if (unknowns === 0) continue;
      const a = this.analyze(grid, isRow, idx);
      if (!a) return { contradiction: true };
      if (!best || a.count < best.count || (a.count === best.count && unknowns < best.unknowns)) {
        best = { id, isRow, idx, count: a.count, unknowns, frac: a.frac };
        if (a.count <= 2) break;
      }
    }
    return best;
  }

  // Failed-literal probing: test both values of promising unknown cells by
  // propagation; a contradiction forces the other value without branching.
  probe(grid) {
    for (;;) {
      const rowU = new Int32Array(this.H);
      const colU = new Int32Array(this.W);
      const unknowns = [];
      for (let y = 0; y < this.H; y++) {
        for (let x = 0; x < this.W; x++) {
          if (grid[y * this.W + x] === UNKNOWN) { rowU[y]++; colU[x]++; unknowns.push(y * this.W + x); }
        }
      }
      if (unknowns.length === 0) return grid;
      unknowns.sort((a, b) => {
        const ka = rowU[(a / this.W) | 0] + colU[a % this.W];
        const kb = rowU[(b / this.W) | 0] + colU[b % this.W];
        return ka - kb || a - b;
      });
      let forcedAny = false;
      this.branchHint = null;
      let bestMinGain = -1;
      let bestSumGain = -1;
      const limit = Math.min(unknowns.length, 700);
      for (let t = 0; t < limit; t++) {
        const gi = unknowns[t];
        if (grid[gi] !== UNKNOWN) continue;
        const y = (gi / this.W) | 0;
        const x = gi % this.W;
        const results = [];
        const gains = [];
        for (const val of [FILLED, EMPTY]) {
          const child = grid.slice();
          child[gi] = val;
          const st = this.propagate(child, [y, this.H + x]);
          if (st === 'solved') return child;
          results.push(st);
          let after = 0;
          for (let i = 0; i < child.length; i++) if (child[i] === UNKNOWN) after++;
          gains.push(unknowns.length - after);
        }
        if (results[0] !== 'contradiction' && results[1] !== 'contradiction') {
          const minGain = Math.min(gains[0], gains[1]);
          const sumGain = gains[0] + gains[1];
          if (minGain > bestMinGain || (minGain === bestMinGain && sumGain > bestSumGain)) {
            bestMinGain = minGain;
            bestSumGain = sumGain;
            this.branchHint = { gi, order: gains[0] >= gains[1] ? [FILLED, EMPTY] : [EMPTY, FILLED] };
          }
        }
        if (results[0] === 'contradiction' && results[1] === 'contradiction') return null;
        if (results[0] === 'contradiction' || results[1] === 'contradiction') {
          grid[gi] = results[0] === 'contradiction' ? EMPTY : FILLED;
          const st = this.propagate(grid, [y, this.H + x]);
          if (st === 'contradiction') return null;
          if (st === 'solved') return grid;
          forcedAny = true;
          break;
        }
      }
      if (!forcedAny) return grid;
    }
  }

  search(grid, seedLines) {
    let seeds = seedLines;
    for (;;) {
      const status = this.propagate(grid, seeds);
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      const probed = this.probe(grid);
      if (!probed) return null;
      grid = probed;
      let done = true;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { done = false; break; }
      if (done) return grid;
      const branch = this.chooseBranch(grid);
      if (!branch) return grid;
      if (branch.contradiction) return null;
      const { isRow, idx } = branch;
      const n = isRow ? this.W : this.H;
      const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
      const cells = this.lineCells(grid, isRow, idx).slice(0, n);

      if (branch.count <= 48) {
        const completions = enumerateLine(clue, cells, n, 48);
        // Order completions by agreement with perpendicular-line fractions.
        const perpFrac = new Float64Array(n).fill(0.5);
        for (let i = 0; i < n; i++) {
          if (cells[i] !== UNKNOWN) continue;
          const pa = this.analyze(grid, !isRow, i);
          perpFrac[i] = pa ? pa.frac[idx] : 0.5;
        }
        const scored = completions.map((comp) => {
          let s = 0;
          for (let i = 0; i < n; i++) {
            if (cells[i] !== UNKNOWN) continue;
            const p = Math.min(0.999, Math.max(0.001, (branch.frac[i] + perpFrac[i]) / 2));
            s += comp[i] === FILLED ? Math.log(p) : Math.log(1 - p);
          }
          return [s, comp];
        }).sort((a, b) => b[0] - a[0]);
        for (const [, comp] of scored) {
          const child = grid.slice();
          const childSeeds = [branch.id];
          for (let i = 0; i < n; i++) {
            const gi = isRow ? idx * this.W + i : i * this.W + idx;
            if (child[gi] === UNKNOWN) {
              child[gi] = comp[i];
              childSeeds.push(isRow ? this.H + i : i);
            }
          }
          const r = this.search(child, childSeeds);
          if (r) return r;
        }
        return null;
      }

      // Cell branching with probing: test both values by propagation first.
      // Prefer the probing hint (largest minimum propagation gain) when present.
      let gi;
      let order;
      let bestPos;
      if (this.branchHint && grid[this.branchHint.gi] === UNKNOWN) {
        gi = this.branchHint.gi;
        order = this.branchHint.order;
        bestPos = isRow ? gi % this.W : (gi / this.W) | 0;
      } else {
        let bestKey = Infinity;
        let bestP = 0.5;
        bestPos = -1;
        for (let i = 0; i < n; i++) {
          if (cells[i] !== UNKNOWN) continue;
          const pa = this.analyze(grid, !isRow, i);
          const perp = pa ? pa.frac[idx] : 0.5;
          const p = (branch.frac[i] + perp) / 2;
          const key = Math.min(p, 1 - p);
          if (key < bestKey) { bestKey = key; bestPos = i; bestP = p; }
        }
        gi = isRow ? idx * this.W + bestPos : bestPos * this.W + idx;
        order = bestP >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      }
      const tried = [];
      const gy = (gi / this.W) | 0;
      const gx = gi % this.W;
      for (const val of order) {
        const child = grid.slice();
        child[gi] = val;
        const st = this.propagate(child, [gy, this.H + gx]);
        tried.push({ child, st });
        if (st === 'solved') return child;
      }
      const alive = tried.filter((t) => t.st !== 'contradiction');
      if (alive.length === 0) return null;
      if (alive.length === 1) {
        grid = alive[0].child;
        seeds = [];
        continue;
      }
      for (const t of alive) {
        const r = this.search(t.child, []);
        if (r) return r;
      }
      return null;
    }
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    try {
      const r = this.search(grid, this.allLineIds());
      if (r) return r;
    } catch (e) {
      if (e.message !== 'budget') throw e;
    }
    const fallback = new Int8Array(this.W * this.H);
    this.work = 0;
    try { this.propagate(fallback, this.allLineIds()); } catch { /* keep partial */ }
    return fallback;
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
for (const { id, puzzle } of puzzles) {
  const area = puzzle.width * puzzle.height;
  const budget = area < 1000 ? 400000 : area < 2500 ? 2500000 : 300000;
  const solver = new Solver(puzzle, budget);
  const grid = solver.solve();
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
