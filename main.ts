// Nonogram solver in pure TypeScript: GAC line propagation (bitset line
// solver) with CDCL learning, reason shrinking, and probing. Work is
// budgeted by solver work units (line analyses plus reason-shrink tests),
// never by the clock, so two executions write identical bytes. Small
// puzzles are solved first; large puzzles get a short probe run and the
// remaining budget is spent on the most promising unsolved ones.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Bitset line GAC solver. Words: 3 x uint32 (96 bits). Boundaries 0..n.
// Cell states: 0 unknown, 1 filled, 2 empty. Forced states written to out.
// Returns false on contradiction. Valid for n <= 95.
// ---------------------------------------------------------------------------

function shl3(d: Int32Array, doff: number, s: Int32Array, soff: number, sh: number): void {
  const ws = sh >> 5;
  const bs = sh & 31;
  for (let i = 2; i >= 0; i--) {
    const j = i - ws;
    let v = 0;
    if (j >= 0) {
      v = s[soff + j] << bs;
      if (bs && j > 0) v |= s[soff + j - 1] >>> (32 - bs);
    }
    d[doff + i] = v;
  }
}

function shr3(d: Int32Array, doff: number, s: Int32Array, soff: number, sh: number): void {
  const ws = sh >> 5;
  const bs = sh & 31;
  for (let i = 0; i < 3; i++) {
    const j = i + ws;
    let v = 0;
    if (j < 3) {
      v = s[soff + j] >>> bs;
      if (bs && j < 2) v |= s[soff + j + 1] << (32 - bs);
    }
    d[doff + i] = v;
  }
}

interface BitsetScratch {
  CF: Int32Array;
  CE: Int32Array;
  EB: Int32Array;
  P: Int32Array;
  Q: Int32Array;
  R: Int32Array;
  S: Int32Array;
  SM: Int32Array;
  EM: Int32Array;
  END: Int32Array;
  t1: Int32Array;
  t2: Int32Array;
  t3: Int32Array;
  cover: Int32Array;
  canE: Int32Array;
}

function makeScratch(maxK: number): BitsetScratch {
  return {
    CF: new Int32Array(3),
    CE: new Int32Array(3),
    EB: new Int32Array(3),
    P: new Int32Array(21),
    Q: new Int32Array(21),
    R: new Int32Array((maxK + 1) * 3),
    S: new Int32Array((maxK + 1) * 3),
    SM: new Int32Array(maxK * 3),
    EM: new Int32Array(maxK * 3),
    END: new Int32Array(maxK * 3),
    t1: new Int32Array(3),
    t2: new Int32Array(3),
    t3: new Int32Array(3),
    cover: new Int32Array(3),
    canE: new Int32Array(3),
  };
}

function extendFwd(X: Int32Array, xo: number, P: Int32Array, t: Int32Array): void {
  for (let it = 0; it < 6; it++) {
    shl3(t, 0, X, xo, 1);
    let changed = false;
    for (let i = 0; i < 3; i++) {
      const nv = X[xo + i] | (t[i] & P[i]);
      if (nv !== X[xo + i]) {
        X[xo + i] = nv;
        changed = true;
      }
    }
    if (!changed) return;
  }
  for (let si = 2; si < 7; si++) {
    shl3(t, 0, X, xo, 1 << si);
    const po = si * 3;
    for (let i = 0; i < 3; i++) X[xo + i] |= t[i] & P[po + i];
  }
}

function extendBack(X: Int32Array, xo: number, Q: Int32Array, t: Int32Array): void {
  for (let it = 0; it < 6; it++) {
    shr3(t, 0, X, xo, 1);
    let changed = false;
    for (let i = 0; i < 3; i++) {
      const nv = X[xo + i] | (t[i] & Q[i]);
      if (nv !== X[xo + i]) {
        X[xo + i] = nv;
        changed = true;
      }
    }
    if (!changed) return;
  }
  for (let si = 2; si < 7; si++) {
    shr3(t, 0, X, xo, 1 << si);
    const po = si * 3;
    for (let i = 0; i < 3; i++) X[xo + i] |= t[i] & Q[po + i];
  }
}

function lineBitset(n: number, blocks: number[], cells: Int8Array, sc: BitsetScratch, out: Int8Array): boolean {
  const k = blocks.length;
  const { CF, CE, EB, P, Q, R, S, SM, EM, END, t1, t2, t3, cover, canE } = sc;
  CF[0] = CF[1] = CF[2] = 0;
  CE[0] = CE[1] = CE[2] = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 2) CF[i >> 5] |= 1 << (i & 31);
    if (cells[i] !== 1) CE[i >> 5] |= 1 << (i & 31);
  }
  shl3(EB, 0, CE, 0, 1);
  P[0] = EB[0];
  P[1] = EB[1];
  P[2] = EB[2];
  for (let si = 1; si < 7; si++) {
    shl3(t1, 0, P, (si - 1) * 3, 1 << (si - 1));
    for (let i = 0; i < 3; i++) P[si * 3 + i] = P[(si - 1) * 3 + i] & t1[i];
  }
  Q[0] = CE[0];
  Q[1] = CE[1];
  Q[2] = CE[2];
  for (let si = 1; si < 7; si++) {
    shr3(t1, 0, Q, (si - 1) * 3, 1 << (si - 1));
    for (let i = 0; i < 3; i++) Q[si * 3 + i] = Q[(si - 1) * 3 + i] & t1[i];
  }
  const nWord = n >> 5;
  const nBit = 1 << (n & 31);
  S.fill(0);
  S[k * 3 + nWord] |= nBit;
  extendBack(S, k * 3, Q, t1);
  for (let j = k - 1; j >= 0; j--) {
    const b = blocks[j];
    shr3(t1, 0, S, (j + 1) * 3, 1);
    for (let i = 0; i < 3; i++) t1[i] &= CE[i];
    if (j + 1 === k) t1[nWord] |= nBit;
    shr3(EM, j * 3, t1, 0, b);
    const smo = j * 3;
    SM[smo] = CF[0];
    SM[smo + 1] = CF[1];
    SM[smo + 2] = CF[2];
    for (let t = 1; t < b; t++) {
      shr3(t2, 0, CF, 0, t);
      for (let i = 0; i < 3; i++) SM[smo + i] &= t2[i];
    }
    for (let s = n - b + 1; s < 96; s++) SM[smo + (s >> 5)] &= ~(1 << (s & 31));
    const sjo = j * 3;
    for (let i = 0; i < 3; i++) S[sjo + i] = SM[smo + i] & EM[smo + i];
    extendBack(S, sjo, Q, t1);
  }
  R.fill(0);
  R[0] = 1;
  extendFwd(R, 0, P, t1);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const rjo = j * 3;
    const smo = j * 3;
    for (let i = 0; i < 3; i++) t1[i] = R[rjo + i] & SM[smo + i];
    shl3(t2, 0, t1, 0, b);
    END[j * 3] = t2[0];
    END[j * 3 + 1] = t2[1];
    END[j * 3 + 2] = t2[2];
    shl3(t3, 0, t2, 0, 1);
    const rno = (j + 1) * 3;
    for (let i = 0; i < 3; i++) R[rno + i] = t3[i] & EB[i];
    if (t2[nWord] & nBit) R[rno + nWord] |= nBit;
    extendFwd(R, rno, P, t1);
  }
  if (!(R[k * 3 + nWord] & nBit)) return false;
  cover[0] = cover[1] = cover[2] = 0;
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const rjo = j * 3;
    const smo = j * 3;
    for (let i = 0; i < 3; i++) t1[i] = R[rjo + i] & SM[smo + i] & EM[smo + i];
    for (let t = 0; t < b; t++) {
      shl3(t2, 0, t1, 0, t);
      cover[0] |= t2[0];
      cover[1] |= t2[1];
      cover[2] |= t2[2];
    }
  }
  cover[0] &= CF[0];
  cover[1] &= CF[1];
  cover[2] &= CF[2];
  canE[0] = canE[1] = canE[2] = 0;
  for (let j = 0; j <= k; j++) {
    shr3(t1, 0, S, j * 3, 1);
    const rjo = j * 3;
    for (let i = 0; i < 3; i++) {
      let r = R[rjo + i];
      if (j > 0) r |= END[(j - 1) * 3 + i];
      canE[i] |= r & t1[i];
    }
  }
  canE[0] &= CE[0];
  canE[1] &= CE[1];
  canE[2] &= CE[2];
  for (let i = 0; i < n; i++) {
    const cf = (cover[i >> 5] >>> (i & 31)) & 1;
    const ce = (canE[i >> 5] >>> (i & 31)) & 1;
    if (!cf && !ce) return false;
    out[i] = cf && ce ? 0 : cf ? 1 : 2;
  }
  return true;
}

// Partial line test for shrinking: mode 0 -> true iff the line is
// satisfiable (forward pass only). mode 1 -> true iff cell vIdx is forced
// to `want` (1 filled, 2 empty) or the line is unsatisfiable.
function lineBitsetPartial(
  n: number,
  blocks: number[],
  cells: Int8Array,
  sc: BitsetScratch,
  mode: number,
  vIdx: number,
  want: number,
): boolean {
  const k = blocks.length;
  const { CF, CE, EB, P, Q, R, S, SM, EM, END, t1, t2, t3 } = sc;
  CF[0] = CF[1] = CF[2] = 0;
  CE[0] = CE[1] = CE[2] = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 2) CF[i >> 5] |= 1 << (i & 31);
    if (cells[i] !== 1) CE[i >> 5] |= 1 << (i & 31);
  }
  shl3(EB, 0, CE, 0, 1);
  P[0] = EB[0];
  P[1] = EB[1];
  P[2] = EB[2];
  for (let si = 1; si < 7; si++) {
    shl3(t1, 0, P, (si - 1) * 3, 1 << (si - 1));
    for (let i = 0; i < 3; i++) P[si * 3 + i] = P[(si - 1) * 3 + i] & t1[i];
  }
  const nWord = n >> 5;
  const nBit = 1 << (n & 31);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const smo = j * 3;
    SM[smo] = CF[0];
    SM[smo + 1] = CF[1];
    SM[smo + 2] = CF[2];
    for (let t = 1; t < b; t++) {
      shr3(t2, 0, CF, 0, t);
      for (let i = 0; i < 3; i++) SM[smo + i] &= t2[i];
    }
    for (let s = n - b + 1; s < 96; s++) SM[smo + (s >> 5)] &= ~(1 << (s & 31));
  }
  R.fill(0);
  R[0] = 1;
  extendFwd(R, 0, P, t1);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    const rjo = j * 3;
    const smo = j * 3;
    for (let i = 0; i < 3; i++) t1[i] = R[rjo + i] & SM[smo + i];
    shl3(t2, 0, t1, 0, b);
    END[j * 3] = t2[0];
    END[j * 3 + 1] = t2[1];
    END[j * 3 + 2] = t2[2];
    shl3(t3, 0, t2, 0, 1);
    const rno = (j + 1) * 3;
    for (let i = 0; i < 3; i++) R[rno + i] = t3[i] & EB[i];
    if (t2[nWord] & nBit) R[rno + nWord] |= nBit;
    extendFwd(R, rno, P, t1);
  }
  const satisfiable = (R[k * 3 + nWord] & nBit) !== 0;
  if (mode === 0) return satisfiable;
  if (!satisfiable) return true;
  Q[0] = CE[0];
  Q[1] = CE[1];
  Q[2] = CE[2];
  for (let si = 1; si < 7; si++) {
    shr3(t1, 0, Q, (si - 1) * 3, 1 << (si - 1));
    for (let i = 0; i < 3; i++) Q[si * 3 + i] = Q[(si - 1) * 3 + i] & t1[i];
  }
  S.fill(0);
  S[k * 3 + nWord] |= nBit;
  extendBack(S, k * 3, Q, t1);
  for (let j = k - 1; j >= 0; j--) {
    const b = blocks[j];
    shr3(t1, 0, S, (j + 1) * 3, 1);
    for (let i = 0; i < 3; i++) t1[i] &= CE[i];
    if (j + 1 === k) t1[nWord] |= nBit;
    shr3(EM, j * 3, t1, 0, b);
    const sjo = j * 3;
    for (let i = 0; i < 3; i++) S[sjo + i] = SM[sjo + i] & EM[sjo + i];
    extendBack(S, sjo, Q, t1);
  }
  let canFill = false;
  if (cells[vIdx] !== 2) {
    for (let j = 0; j < k && !canFill; j++) {
      const b = blocks[j];
      const rjo = j * 3;
      const smo = j * 3;
      for (let i = 0; i < 3; i++) t1[i] = R[rjo + i] & SM[smo + i] & EM[smo + i];
      for (let s = Math.max(0, vIdx - b + 1); s <= Math.min(vIdx, n - b); s++) {
        if ((t1[s >> 5] >>> (s & 31)) & 1) {
          canFill = true;
          break;
        }
      }
    }
  }
  let canEmpty = false;
  if (cells[vIdx] !== 1) {
    for (let j = 0; j <= k; j++) {
      const rjo = j * 3;
      let r = (R[rjo + (vIdx >> 5)] >>> (vIdx & 31)) & 1;
      if (!r && j > 0) r = (END[(j - 1) * 3 + (vIdx >> 5)] >>> (vIdx & 31)) & 1;
      if (!r) continue;
      const sBit = (S[j * 3 + ((vIdx + 1) >> 5)] >>> ((vIdx + 1) & 31)) & 1;
      if (sBit) {
        canEmpty = true;
        break;
      }
    }
  }
  if (want === 1) return canFill && !canEmpty;
  return canEmpty && !canFill;
}

// ---------------------------------------------------------------------------
// CDCL solver over cells. Line propagations give reasons (subsets of the
// line's assignments, shrunk by delta debugging); learned clauses use
// watched literals. Branching is probing-based: candidate cells are probed
// on both values, probing contradictions are learned from, and the branch
// maximizes the product of propagation gains.
// ---------------------------------------------------------------------------

interface Line {
  cells: Int32Array;
  blocks: number[];
  n: number;
  pos: Map<number, number>;
}

interface Clause {
  lits: Int32Array | null;
  lbd: number;
}

interface SolveResult {
  ok: boolean;
  work: number;
  conflicts: number;
  minU: number;
}

const PROBE_CANDIDATES = 100;
const SHRINK_CAP = 1000000;
const SHRINK_THRESHOLD = 10;
const CACHE_CAP = 1000000;

class Solver {
  private w: number;
  private h: number;
  private nVars: number;
  private lines: Line[] = [];
  private varRow: Int32Array;
  private varCol: Int32Array;
  private lineUnknowns: Int32Array;
  private lineHash1: Int32Array;
  private lineHash2: Int32Array;
  private rand1: Int32Array;
  private rand2: Int32Array;
  private val: Int8Array;
  private level: Int32Array;
  private trailPos: Int32Array;
  private reasonLine: Int32Array;
  private reasonClause: Int32Array;
  private activity: Float64Array;
  private phase: Int8Array;
  private seen: Uint8Array;
  private trail: number[] = [];
  private trailLim: number[] = [];
  private qhead = 0;
  private decisionLevel = 0;
  private varInc = 1;
  private reasonCache = new Map<number, number[]>();
  private clauses: Clause[] = [];
  private watchers: number[][];
  private learnts: number[] = [];
  private bsScratch: BitsetScratch;
  private lineCells: Int8Array;
  private forcedBuf: Int8Array;
  private lineQueue: number[] = [];
  private inQueue: Uint8Array;
  work = 0;
  conflicts = 0;
  private minUnknowns: number;
  private unknowns: number;
  private conflictLine = -1;
  private conflictClause = -1;
  private shrinkBudget = 0;
  private lineCache = new Map<number, { h2: number; v: Int8Array | null }>();
  private shrinkCache = new Map<number, { h2: number; v: boolean }>();
  private workBudget = 0;
  private lubyIdx = 0;
  private conflictsAtRestart = 0;
  private reduceAt = 2000;
  private solved = false;

  constructor(p: Puzzle) {
    this.w = p.width;
    this.h = p.height;
    const { width: w, height: h } = p;
    this.nVars = w * h;
    for (let y = 0; y < h; y++) {
      const cells = new Int32Array(w);
      for (let x = 0; x < w; x++) cells[x] = y * w + x;
      this.lines.push({ cells, blocks: p.rows[y], n: w, pos: new Map() });
    }
    for (let x = 0; x < w; x++) {
      const cells = new Int32Array(h);
      for (let y = 0; y < h; y++) cells[y] = y * w + x;
      this.lines.push({ cells, blocks: p.cols[x], n: h, pos: new Map() });
    }
    this.varRow = new Int32Array(this.nVars);
    this.varCol = new Int32Array(this.nVars);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        this.varRow[y * w + x] = y;
        this.varCol[y * w + x] = h + x;
      }
    }
    this.lineUnknowns = new Int32Array(this.lines.length);
    this.lineHash1 = new Int32Array(this.lines.length);
    this.lineHash2 = new Int32Array(this.lines.length);
    this.rand1 = new Int32Array(this.nVars * 2);
    this.rand2 = new Int32Array(this.nVars * 2);
    {
      let seed = 0x9e3779b9;
      const rnd = (): number => {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return seed | 0;
      };
      for (let i = 0; i < this.nVars * 2; i++) {
        this.rand1[i] = rnd();
        this.rand2[i] = rnd();
      }
    }
    this.lines.forEach((l, i) => {
      this.lineUnknowns[i] = l.n;
      l.cells.forEach((c, idx) => l.pos.set(c, idx));
    });
    this.val = new Int8Array(this.nVars);
    this.level = new Int32Array(this.nVars);
    this.trailPos = new Int32Array(this.nVars);
    this.reasonLine = new Int32Array(this.nVars).fill(-1);
    this.reasonClause = new Int32Array(this.nVars).fill(-1);
    this.activity = new Float64Array(this.nVars);
    this.phase = new Int8Array(this.nVars).fill(1);
    this.seen = new Uint8Array(this.nVars);
    this.watchers = Array.from({ length: this.nVars * 2 }, () => []);
    const maxN = Math.max(w, h);
    const maxK = Math.max(...p.rows.map((r) => r.length), ...p.cols.map((c) => c.length), 1);
    this.bsScratch = makeScratch(maxK);
    this.lineCells = new Int8Array(maxN);
    this.forcedBuf = new Int8Array(maxN);
    this.inQueue = new Uint8Array(this.lines.length);
    this.minUnknowns = this.nVars;
    this.unknowns = this.nVars;
    this.initActivity();
  }

  private initActivity(): void {
    const cap = 4096;
    for (const line of this.lines) {
      const { n, blocks } = line;
      const k = blocks.length;
      const W = n + 1;
      const F = new Float64Array((k + 1) * W);
      F[0] = 1;
      for (let i = 1; i <= n; i++) F[i] = F[i - 1];
      for (let j = 1; j <= k; j++) {
        const b = blocks[j - 1];
        for (let i = 0; i <= n; i++) {
          let v = 0;
          if (i >= b) v += i - b === 0 ? F[(j - 1) * W] : F[(j - 1) * W + i - b - 1];
          if (i > 0) v += F[j * W + i - 1];
          F[j * W + i] = Math.min(v, cap);
        }
      }
      const placements = Math.max(1, F[k * W + n]);
      const add = 1 / placements;
      for (let i = 0; i < n; i++) this.activity[line.cells[i]] += add;
    }
  }

  private litOf(v: number): number {
    return v * 2 + (this.val[v] === 1 ? 0 : 1);
  }

  private enqueueLine(li: number): void {
    if (!this.inQueue[li]) {
      this.inQueue[li] = 1;
      this.lineQueue.push(li);
    }
  }

  private assign(v: number, value: number, reasonLine: number, reasonClause: number): void {
    this.val[v] = value;
    this.level[v] = this.decisionLevel;
    this.trailPos[v] = this.trail.length;
    this.trail.push(v * 2 + (value === 1 ? 0 : 1));
    this.reasonLine[v] = reasonLine;
    this.reasonClause[v] = reasonClause;
    this.unknowns--;
    this.lineUnknowns[this.varRow[v]]--;
    this.lineUnknowns[this.varCol[v]]--;
    const si = v * 2 + (value === 1 ? 0 : 1);
    this.lineHash1[this.varRow[v]] ^= this.rand1[si];
    this.lineHash2[this.varRow[v]] ^= this.rand2[si];
    this.lineHash1[this.varCol[v]] ^= this.rand1[si];
    this.lineHash2[this.varCol[v]] ^= this.rand2[si];
    this.enqueueLine(this.varRow[v]);
    this.enqueueLine(this.varCol[v]);
  }

  private lineSolve(li: number, lc: Int8Array): boolean {
    const line = this.lines[li];
    const n = line.n;
    this.work++;
    const key = li * 4294967296 + (this.lineHash1[li] >>> 0);
    const hit = this.lineCache.get(key);
    if (hit !== undefined && hit.h2 === this.lineHash2[li]) {
      if (hit.v === null) return false;
      this.forcedBuf.set(hit.v);
      return true;
    }
    const ok = lineBitset(n, line.blocks, lc, this.bsScratch, this.forcedBuf);
    if (this.lineCache.size > CACHE_CAP) this.lineCache.clear();
    this.lineCache.set(key, { h2: this.lineHash2[li], v: ok ? Int8Array.from(this.forcedBuf.subarray(0, n)) : null });
    return ok;
  }

  private analyzeLine(li: number): boolean {
    const line = this.lines[li];
    const { cells, n } = line;
    const lc = this.lineCells;
    for (let i = 0; i < n; i++) {
      const v = this.val[cells[i]];
      lc[i] = v === 0 ? 0 : v === 1 ? 1 : 2;
    }
    const ok = this.lineSolve(li, lc);
    if (!ok) {
      this.conflictLine = li;
      return false;
    }
    const forced = this.forcedBuf;
    for (let i = 0; i < n; i++) {
      const f = forced[i];
      if (!f) continue;
      const v = cells[i];
      if (this.val[v] === 0) this.assign(v, f === 1 ? 1 : -1, li, -1);
    }
    return true;
  }

  private propagateClauses(p: number): boolean {
    const f = p ^ 1;
    const ws = this.watchers[p];
    let i = 0;
    let j = 0;
    while (i < ws.length) {
      const ci = ws[i];
      const clause = this.clauses[ci];
      const lits = clause.lits as Int32Array;
      if (lits[0] === f) {
        lits[0] = lits[1];
        lits[1] = f;
      }
      const first = lits[0];
      const fv = this.val[first >> 1];
      if (fv !== 0 && ((first & 1) === 0) === (fv === 1)) {
        ws[j++] = ci;
        i++;
        continue;
      }
      let found = false;
      for (let k = 2; k < lits.length; k++) {
        const lk = lits[k];
        const kv = this.val[lk >> 1];
        if (kv === 0 || ((lk & 1) === 0) === (kv === 1)) {
          lits[1] = lk;
          lits[k] = f;
          this.watchers[lk ^ 1].push(ci);
          found = true;
          break;
        }
      }
      if (found) {
        i++;
        continue;
      }
      ws[j++] = ci;
      i++;
      if (fv === 0) {
        this.assign(first >> 1, (first & 1) === 0 ? 1 : -1, -1, ci);
      } else {
        while (i < ws.length) ws[j++] = ws[i++];
        ws.length = j;
        this.conflictClause = ci;
        return false;
      }
    }
    ws.length = j;
    return true;
  }

  private propagate(): boolean {
    while (true) {
      while (this.qhead < this.trail.length) {
        const p = this.trail[this.qhead++];
        if (!this.propagateClauses(p)) return false;
      }
      if (this.lineQueue.length === 0) return true;
      const li = this.lineQueue.pop() as number;
      this.inQueue[li] = 0;
      if (!this.analyzeLine(li)) return false;
    }
  }

  private lineReasonLits(v: number): number[] {
    const cached = this.reasonCache.get(v);
    if (cached) return cached;
    const li = this.reasonLine[v];
    const line = this.lines[li];
    const tp = this.trailPos[v];
    let lits: number[] = [];
    for (let i = 0; i < line.n; i++) {
      const u = line.cells[i];
      if (u !== v && this.val[u] !== 0 && this.trailPos[u] < tp) lits.push(this.litOf(u) ^ 1);
    }
    if (lits.length > SHRINK_THRESHOLD && this.shrinkBudget > 0) lits = this.shrinkLits(li, v, lits, false);
    this.reasonCache.set(v, lits);
    return lits;
  }

  private shrinkTest(li: number, v: number, lits: number[]): boolean {
    const line = this.lines[li];
    const lc = this.lineCells;
    lc.fill(0, 0, line.n);
    for (const l of lits) {
      const idx = line.pos.get(l >> 1);
      if (idx !== undefined) lc[idx] = (l & 1) === 1 ? 1 : 2;
    }
    this.shrinkBudget--;
    this.work++;
    let h1 = 0;
    let h2 = 0;
    for (let i = 0; i < line.n; i++) {
      if (lc[i] === 1) {
        const si = line.cells[i] * 2;
        h1 ^= this.rand1[si];
        h2 ^= this.rand2[si];
      } else if (lc[i] === 2) {
        const si = line.cells[i] * 2 + 1;
        h1 ^= this.rand1[si];
        h2 ^= this.rand2[si];
      }
    }
    const idx = v < 0 ? -1 : (line.pos.get(v) as number);
    const want = v < 0 ? 0 : this.val[v] === 1 ? 1 : 2;
    const key = (li * 512 + (idx + 1) * 4 + want) * 4294967296 + (h1 >>> 0);
    const hit = this.shrinkCache.get(key);
    if (hit !== undefined && hit.h2 === h2) return hit.v;
    const res =
      v < 0
        ? !lineBitsetPartial(line.n, line.blocks, lc, this.bsScratch, 0, -1, 0)
        : lineBitsetPartial(line.n, line.blocks, lc, this.bsScratch, 1, idx, want);
    if (this.shrinkCache.size > CACHE_CAP) this.shrinkCache.clear();
    this.shrinkCache.set(key, { h2, v: res });
    return res;
  }

  private shrinkLits(li: number, v: number, lits: number[], isConflict: boolean): number[] {
    const test = (cand: number[]): boolean =>
      cand.length > 0 && this.shrinkBudget > 0 && this.shrinkTest(li, isConflict ? -1 : v, cand);
    let cur = lits.slice();
    let chunk = Math.max(1, Math.floor(cur.length / 2));
    while (chunk >= 1 && this.shrinkBudget > 0) {
      let i = 0;
      let removed = false;
      while (i < cur.length && this.shrinkBudget > 0) {
        const cand = cur.slice(0, i).concat(cur.slice(i + chunk));
        if (cand.length > 0 && test(cand)) {
          cur = cand;
          removed = true;
        } else {
          i += chunk;
        }
      }
      if (!removed) chunk = Math.floor(chunk / 2);
    }
    return cur;
  }

  private analyze(): { learnt: Int32Array; backLevel: number; lbd: number } {
    const learnt: number[] = [0];
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
    this.shrinkBudget = SHRINK_CAP;
    let conflLits: number[];
    if (this.conflictClause >= 0) {
      conflLits = Array.from(this.clauses[this.conflictClause].lits as Int32Array);
    } else {
      const li = this.conflictLine;
      const line = this.lines[li];
      conflLits = [];
      for (let i = 0; i < line.n; i++) {
        const u = line.cells[i];
        if (this.val[u] !== 0) conflLits.push(this.litOf(u) ^ 1);
      }
      conflLits = this.shrinkLits(li, -1, conflLits, true);
    }
    const levelsSeen = new Set<number>();
    do {
      for (const l of conflLits) {
        const v = l >> 1;
        if (p >= 0 && v === (p >> 1)) continue;
        if (!this.seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          this.seen[v] = 1;
          if (this.level[v] >= this.decisionLevel) pathC++;
          else {
            learnt.push(l);
            levelsSeen.add(this.level[v]);
          }
        }
      }
      while (!this.seen[this.trail[idx] >> 1]) idx--;
      p = this.trail[idx--];
      this.seen[p >> 1] = 0;
      pathC--;
      if (pathC > 0) {
        const v = p >> 1;
        if (this.reasonClause[v] >= 0) conflLits = Array.from(this.clauses[this.reasonClause[v]].lits as Int32Array);
        else conflLits = this.lineReasonLits(v);
      }
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    for (let i = 1; i < learnt.length; i++) this.seen[learnt[i] >> 1] = 0;
    if (learnt.length > 2) {
      let abstractLevels = 0;
      for (let i = 1; i < learnt.length; i++) abstractLevels |= 1 << (this.level[learnt[i] >> 1] & 31);
      for (let i = 1; i < learnt.length; i++) this.seen[learnt[i] >> 1] = 1;
      const minimized: number[] = [learnt[0]];
      for (let i = 1; i < learnt.length; i++) {
        if (!this.litRedundant(learnt[i], abstractLevels)) minimized.push(learnt[i]);
      }
      for (let i = 1; i < learnt.length; i++) this.seen[learnt[i] >> 1] = 0;
      learnt.length = 0;
      learnt.push(...minimized);
    }
    let backLevel = 0;
    for (let i = 1; i < learnt.length; i++) {
      const lv = this.level[learnt[i] >> 1];
      if (lv > backLevel) {
        backLevel = lv;
        const t = learnt[1];
        learnt[1] = learnt[i];
        learnt[i] = t;
      }
    }
    return { learnt: Int32Array.from(learnt), backLevel, lbd: levelsSeen.size + 1 };
  }

  private litRedundant(p: number, abstractLevels: number): boolean {
    const stack: number[] = [p];
    const added: number[] = [];
    while (stack.length) {
      const q = stack.pop() as number;
      const v = q >> 1;
      let reasonLits: number[] | Int32Array;
      if (this.reasonClause[v] >= 0) reasonLits = this.clauses[this.reasonClause[v]].lits as Int32Array;
      else if (this.reasonLine[v] >= 0) reasonLits = this.lineReasonLits(v);
      else {
        for (const a of added) this.seen[a] = 0;
        return false;
      }
      for (const l of reasonLits) {
        const u = l >> 1;
        if (u === v) continue;
        if (!this.seen[u] && this.level[u] > 0) {
          const hasReason = this.reasonClause[u] >= 0 || this.reasonLine[u] >= 0;
          if (hasReason && (abstractLevels & (1 << (this.level[u] & 31))) !== 0) {
            this.seen[u] = 1;
            added.push(u);
            stack.push(l);
          } else {
            for (const a of added) this.seen[a] = 0;
            return false;
          }
        }
      }
    }
    for (const a of added) this.seen[a] = 0;
    return true;
  }

  private bumpVar(v: number): void {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
  }

  private cancelUntil(level: number): void {
    if (this.decisionLevel <= level) return;
    const target = this.trailLim[level];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i] >> 1;
      this.phase[v] = this.val[v];
      this.val[v] = 0;
      this.reasonLine[v] = -1;
      this.reasonClause[v] = -1;
      this.reasonCache.delete(v);
      this.unknowns++;
      this.lineUnknowns[this.varRow[v]]++;
      this.lineUnknowns[this.varCol[v]]++;
      const si = v * 2 + (this.phase[v] === 1 ? 0 : 1);
      this.lineHash1[this.varRow[v]] ^= this.rand1[si];
      this.lineHash2[this.varRow[v]] ^= this.rand2[si];
      this.lineHash1[this.varCol[v]] ^= this.rand1[si];
      this.lineHash2[this.varCol[v]] ^= this.rand2[si];
    }
    this.trail.length = target;
    this.qhead = Math.min(this.qhead, target);
    this.trailLim.length = level;
    this.decisionLevel = level;
  }

  private addClause(lits: Int32Array, lbd: number): number {
    const ci = this.clauses.length;
    this.clauses.push({ lits, lbd });
    this.learnts.push(ci);
    if (lits.length > 1) {
      this.watchers[lits[0] ^ 1].push(ci);
      this.watchers[lits[1] ^ 1].push(ci);
    }
    return ci;
  }

  private reduceDB(): void {
    const keep: number[] = [];
    const cand: number[] = [];
    for (const ci of this.learnts) {
      const c = this.clauses[ci];
      const lits = c.lits as Int32Array;
      const asserting = this.reasonClause[lits[0] >> 1] === ci && this.val[lits[0] >> 1] !== 0;
      if (c.lbd <= 2 || asserting) keep.push(ci);
      else cand.push(ci);
    }
    cand.sort((a, b) => this.clauses[b].lbd - this.clauses[a].lbd);
    const remove = new Set(cand.slice(0, Math.floor(cand.length / 2)));
    for (const ci of remove) {
      const c = this.clauses[ci];
      const lits = c.lits as Int32Array;
      for (const wl of [lits[0] ^ 1, lits[1] ^ 1]) {
        const ws = this.watchers[wl];
        const k = ws.indexOf(ci);
        if (k >= 0) ws.splice(k, 1);
      }
      c.lits = null;
    }
    this.learnts = keep.concat(cand.slice(Math.floor(cand.length / 2)));
  }

  private pickBranchVar(): number {
    let best = -1;
    let bestAct = -1;
    for (let v = 0; v < this.nVars; v++) {
      if (this.val[v] === 0 && this.activity[v] > bestAct) {
        bestAct = this.activity[v];
        best = v;
      }
    }
    return best;
  }

  private probeCandidates(): number[] {
    const all: number[] = [];
    for (let v = 0; v < this.nVars; v++) if (this.val[v] === 0) all.push(v);
    return all.sort((a, b) => this.activity[b] - this.activity[a]).slice(0, PROBE_CANDIDATES);
  }

  // Probe candidates on both values. Returns true when a probing
  // contradiction was learned from (caller re-propagates); otherwise a
  // branch decision maximizing the product of propagation gains.
  private decideProbe(): true | { v: number; value: number } {
    const cands = this.probeCandidates();
    let best: { v: number; value: number; score: number } | null = null;
    for (const v of cands) {
      const gains = [0, 0];
      for (let vi = 0; vi < 2; vi++) {
        const value = vi === 0 ? 1 : -1;
        this.trailLim.push(this.trail.length);
        this.decisionLevel++;
        const before = this.trail.length;
        this.assign(v, value, -1, -1);
        this.conflictLine = -1;
        this.conflictClause = -1;
        const ok = this.propagate();
        if (!ok) {
          this.conflicts++;
          const { learnt, backLevel, lbd } = this.analyze();
          this.cancelUntil(backLevel);
          const ci = learnt.length > 1 ? this.addClause(learnt, lbd) : -1;
          const av = learnt[0] >> 1;
          this.assign(av, (learnt[0] & 1) === 0 ? 1 : -1, -1, ci);
          this.varInc *= 1 / 0.95;
          return true;
        }
        gains[vi] = this.trail.length - before;
        this.cancelUntil(this.decisionLevel - 1);
        if (this.work >= this.workBudget) break;
      }
      const score = gains[0] * gains[1] + gains[0] + gains[1];
      if (!best || score > best.score) best = { v, value: gains[0] >= gains[1] ? 1 : -1, score };
      if (this.work >= this.workBudget) break;
    }
    if (!best) {
      const v = this.pickBranchVar();
      return { v, value: this.phase[v] };
    }
    return best;
  }

  private luby(i: number): number {
    let k = 1;
    while ((1 << k) - 1 < i + 1) k++;
    if (i + 1 === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - ((1 << (k - 1)) - 1));
  }

  // Solve until the cumulative work budget is reached. May be called again
  // with a larger budget to resume from the current search state.
  solve(workBudget: number): SolveResult {
    this.workBudget = workBudget;
    if (this.solved) return { ok: true, work: this.work, conflicts: this.conflicts, minU: 0 };
    for (let li = 0; li < this.lines.length; li++) this.enqueueLine(li);
    while (true) {
      this.conflictLine = -1;
      this.conflictClause = -1;
      const ok = this.propagate();
      if (this.unknowns < this.minUnknowns) this.minUnknowns = this.unknowns;
      if (!ok) {
        this.conflicts++;
        if (this.decisionLevel === 0) {
          return { ok: false, work: this.work, conflicts: this.conflicts, minU: this.minUnknowns };
        }
        const { learnt, backLevel, lbd } = this.analyze();
        this.cancelUntil(backLevel);
        const ci = learnt.length > 1 ? this.addClause(learnt, lbd) : -1;
        const av = learnt[0] >> 1;
        this.assign(av, (learnt[0] & 1) === 0 ? 1 : -1, -1, ci);
        this.varInc *= 1 / 0.95;
        if (this.work >= workBudget) {
          return { ok: false, work: this.work, conflicts: this.conflicts, minU: this.minUnknowns };
        }
        if (this.conflicts - this.conflictsAtRestart >= 100 * this.luby(this.lubyIdx)) {
          this.lubyIdx++;
          this.conflictsAtRestart = this.conflicts;
          this.cancelUntil(0);
        }
        if (this.learnts.length >= this.reduceAt) {
          this.reduceDB();
          this.reduceAt = Math.floor(this.reduceAt * 1.1) + 500;
        }
      } else {
        if (this.unknowns === 0) {
          this.solved = true;
          return { ok: true, work: this.work, conflicts: this.conflicts, minU: 0 };
        }
        if (this.work >= workBudget) {
          return { ok: false, work: this.work, conflicts: this.conflicts, minU: this.minUnknowns };
        }
        const r = this.decideProbe();
        if (r === true) {
          if (this.work >= workBudget) {
            return { ok: false, work: this.work, conflicts: this.conflicts, minU: this.minUnknowns };
          }
          continue;
        }
        this.trailLim.push(this.trail.length);
        this.decisionLevel++;
        this.assign(r.v, r.value, -1, -1);
      }
    }
  }

  grid(): Int8Array {
    const g = new Int8Array(this.nVars);
    for (let i = 0; i < this.nVars; i++) g[i] = this.val[i] === 1 ? 1 : 0;
    return g;
  }
}

// ---------------------------------------------------------------------------
// Budget allocation: small puzzles first, then a probe run for each large
// puzzle, then the remaining budget on the most promising unsolved ones
// (ranked by conflicts per work unit, then by fewest unknowns reached).
// ---------------------------------------------------------------------------

const TOTAL_WORK = 3200000;
const SMALL_CAP = 600000;
const PROBE_WORK = 200000;
const SMALL_AREA = 2500;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);

let remaining = TOTAL_WORK;
const solvers = new Map<string, Solver>();
const results = new Map<string, SolveResult>();

function run(id: string, puzzle: Puzzle, share: number): SolveResult {
  let solver = solvers.get(id);
  if (!solver) {
    solver = new Solver(puzzle);
    solvers.set(id, solver);
  }
  const before = solver.work;
  const r = solver.solve(before + share);
  remaining -= solver.work - before;
  results.set(id, r);
  return r;
}

for (const { id, puzzle } of puzzles) {
  const area = puzzle.width * puzzle.height;
  if (area >= SMALL_AREA) continue;
  if (remaining <= 0) {
    results.set(id, { ok: false, work: 0, conflicts: 0, minU: area });
    continue;
  }
  run(id, puzzle, Math.min(SMALL_CAP, remaining));
}

const large = puzzles.filter(({ puzzle }) => puzzle.width * puzzle.height >= SMALL_AREA);
for (const { id, puzzle } of large) {
  if (remaining <= 0) {
    results.set(id, { ok: false, work: 0, conflicts: 0, minU: puzzle.width * puzzle.height });
    continue;
  }
  run(id, puzzle, Math.min(PROBE_WORK, remaining));
}

const unsolved = large
  .filter(({ id }) => !results.get(id)?.ok)
  .sort((a, b) => {
    const ra = results.get(a.id) as SolveResult;
    const rb = results.get(b.id) as SolveResult;
    return ra.minU - rb.minU || rb.conflicts - ra.conflicts;
  });

for (let round = 0; round < 3; round++) {
  const pending = unsolved.filter(({ id }) => !results.get(id)?.ok);
  if (pending.length === 0 || remaining <= 100000) break;
  for (let i = 0; i < pending.length; i++) {
    if (remaining <= 100000) break;
    const share = i === 0 ? remaining : Math.floor(remaining / (pending.length - i));
    run(pending[i].id, pending[i].puzzle, Math.min(Math.max(share, 200000), remaining));
  }
}

for (const { id, puzzle } of puzzles) {
  const solver = solvers.get(id);
  const grid = solver ? solver.grid() : new Int8Array(puzzle.width * puzzle.height);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
