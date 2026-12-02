// Nonogram solver in pure TypeScript: GAC line propagation (precomputed-automaton line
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

// Precomputed automaton line solver. States are laid out per block as
// start_j, run_1..run_bj, followed by one accept state, so both the fill
// transition and the block-ending empty transition are a left shift by one
// under different masks. Four words cover every valid clue for n <= 126.
interface AutoScratch {
  F: Int32Array;
  B: Int32Array;
  F3: Int32Array;
  B3: Int32Array;
}

function makeAutoScratch(maxN: number): AutoScratch {
  return {
    F: new Int32Array((maxN + 1) * 4),
    B: new Int32Array((maxN + 1) * 4),
    F3: new Int32Array((maxN + 1) * 3),
    B3: new Int32Array((maxN + 1) * 3),
  };
}

function buildAuto(blocks: number[]): Int32Array {
  const auto = new Int32Array(21);
  let base = 0;
  const setBit = (maskOff: number, state: number): void => {
    auto[maskOff + (state >> 5)] |= 1 << (state & 31);
  };
  for (let j = 0; j < blocks.length; j++) {
    const b = blocks[j];
    setBit(0, base);
    for (let r = 0; r < b; r++) setBit(4, base + r);
    setBit(8, base + b);
    base += b + 1;
  }
  setBit(0, base);
  setBit(12, base);
  if (blocks.length > 0) setBit(12, base - 1);
  for (let i = 0; i < 4; i++) auto[16 + i] = auto[4 + i] | auto[8 + i];
  auto[20] = base + 1 <= 96 ? 3 : 4;
  return auto;
}

function lineAuto3(n: number, auto: Int32Array, cells: Int8Array, sc: AutoScratch, out: Int8Array): boolean {
  const F = sc.F3;
  const B = sc.B3;
  const g0 = auto[0], g1 = auto[1], g2 = auto[2];
  const f0 = auto[4], f1 = auto[5], f2 = auto[6];
  const e0 = auto[8], e1 = auto[9], e2 = auto[10];
  const a0m = auto[16], a1m = auto[17], a2m = auto[18];
  F[0] = 1; F[1] = 0; F[2] = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2];
    let n0 = 0, n1 = 0, n2 = 0;
    const c = cells[i];
    if (c === 0) {
      const a0 = x0 & a0m, a1 = x1 & a1m, a2 = x2 & a2m;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
    } else if (c === 1) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2;
      n0 = a0 << 1;
      n1 = (a1 << 1) | (a0 >>> 31);
      n2 = (a2 << 1) | (a1 >>> 31);
    } else {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
    }
    F[o + 3] = n0; F[o + 4] = n1; F[o + 5] = n2;
    if ((n0 | n1 | n2) === 0) return false;
  }
  const no = n * 3;
  if (((F[no] & auto[12]) | (F[no + 1] & auto[13]) | (F[no + 2] & auto[14])) === 0) return false;
  B[no] = auto[12]; B[no + 1] = auto[13]; B[no + 2] = auto[14];
  for (let i = n - 1; i >= 0; i--) {
    const o = i * 3;
    const y0 = B[o + 3], y1 = B[o + 4], y2 = B[o + 5];
    const s0 = (y0 >>> 1) | (y1 << 31);
    const s1 = (y1 >>> 1) | (y2 << 31);
    const s2 = y2 >>> 1;
    let p0 = 0, p1 = 0, p2 = 0;
    const c = cells[i];
    if (c === 0) {
      p0 = (y0 & g0) | (s0 & a0m);
      p1 = (y1 & g1) | (s1 & a1m);
      p2 = (y2 & g2) | (s2 & a2m);
    } else if (c === 1) {
      p0 = s0 & f0; p1 = s1 & f1; p2 = s2 & f2;
    } else {
      p0 = (y0 & g0) | (s0 & e0);
      p1 = (y1 & g1) | (s1 & e1);
      p2 = (y2 & g2) | (s2 & e2);
    }
    B[o] = p0; B[o + 1] = p1; B[o + 2] = p2;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2];
    const y0 = B[o + 3], y1 = B[o + 4], y2 = B[o + 5];
    let canFill = false;
    let canEmpty = false;
    const c = cells[i];
    if (c !== 2) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2;
      canFill = ((a0 << 1) & y0) !== 0 || (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 || (((a2 << 1) | (a1 >>> 31)) & y2) !== 0;
    }
    if (c !== 1) {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2;
      canEmpty =
        ((x0 & g0) & y0) !== 0 || ((x1 & g1) & y1) !== 0 || ((x2 & g2) & y2) !== 0 ||
        ((a0 << 1) & y0) !== 0 || (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 || (((a2 << 1) | (a1 >>> 31)) & y2) !== 0;
    }
    if (!canFill && !canEmpty) return false;
    out[i] = canFill && canEmpty ? 0 : canFill ? 1 : 2;
  }
  return true;
}

function lineAutoPartial3(n: number, auto: Int32Array, cells: Int8Array, sc: AutoScratch, mode: number, vIdx: number, want: number): boolean {
  const F = sc.F3;
  const B = sc.B3;
  const g0 = auto[0], g1 = auto[1], g2 = auto[2];
  const f0 = auto[4], f1 = auto[5], f2 = auto[6];
  const e0 = auto[8], e1 = auto[9], e2 = auto[10];
  const a0m = auto[16], a1m = auto[17], a2m = auto[18];
  const upto = mode === 0 ? n : vIdx;
  F[0] = 1; F[1] = 0; F[2] = 0;
  for (let i = 0; i < upto; i++) {
    const o = i * 3;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2];
    let n0 = 0, n1 = 0, n2 = 0;
    const c = cells[i];
    if (c === 0) {
      const a0 = x0 & a0m, a1 = x1 & a1m, a2 = x2 & a2m;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
    } else if (c === 1) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2;
      n0 = a0 << 1;
      n1 = (a1 << 1) | (a0 >>> 31);
      n2 = (a2 << 1) | (a1 >>> 31);
    } else {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
    }
    F[o + 3] = n0; F[o + 4] = n1; F[o + 5] = n2;
    if ((n0 | n1 | n2) === 0) return mode === 1;
  }
  if (mode === 0) {
    const no = n * 3;
    return ((F[no] & auto[12]) | (F[no + 1] & auto[13]) | (F[no + 2] & auto[14])) !== 0;
  }
  const no = n * 3;
  B[no] = auto[12]; B[no + 1] = auto[13]; B[no + 2] = auto[14];
  for (let i = n - 1; i > vIdx; i--) {
    const o = i * 3;
    const y0 = B[o + 3], y1 = B[o + 4], y2 = B[o + 5];
    const s0 = (y0 >>> 1) | (y1 << 31);
    const s1 = (y1 >>> 1) | (y2 << 31);
    const s2 = y2 >>> 1;
    let p0 = 0, p1 = 0, p2 = 0;
    const c = cells[i];
    if (c === 0) {
      p0 = (y0 & g0) | (s0 & a0m);
      p1 = (y1 & g1) | (s1 & a1m);
      p2 = (y2 & g2) | (s2 & a2m);
    } else if (c === 1) {
      p0 = s0 & f0; p1 = s1 & f1; p2 = s2 & f2;
    } else {
      p0 = (y0 & g0) | (s0 & e0);
      p1 = (y1 & g1) | (s1 & e1);
      p2 = (y2 & g2) | (s2 & e2);
    }
    B[o] = p0; B[o + 1] = p1; B[o + 2] = p2;
    if ((p0 | p1 | p2) === 0) return true;
  }
  const o = vIdx * 3;
  const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2];
  const y0 = B[o + 3], y1 = B[o + 4], y2 = B[o + 5];
  let canFill = false;
  let canEmpty = false;
  const c = cells[vIdx];
  if (c !== 2) {
    const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2;
    canFill = ((a0 << 1) & y0) !== 0 || (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 || (((a2 << 1) | (a1 >>> 31)) & y2) !== 0;
  }
  if (c !== 1) {
    const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2;
    canEmpty =
      ((x0 & g0) & y0) !== 0 || ((x1 & g1) & y1) !== 0 || ((x2 & g2) & y2) !== 0 ||
      ((a0 << 1) & y0) !== 0 || (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 || (((a2 << 1) | (a1 >>> 31)) & y2) !== 0;
  }
  if (!canFill && !canEmpty) return true;
  return want === 1 ? canFill && !canEmpty : canEmpty && !canFill;
}

function lineAuto(n: number, auto: Int32Array, cells: Int8Array, sc: AutoScratch, out: Int8Array): boolean {
  if (auto[20] === 3) return lineAuto3(n, auto, cells, sc, out);
  const F = sc.F;
  const B = sc.B;
  const g0 = auto[0], g1 = auto[1], g2 = auto[2], g3 = auto[3];
  const f0 = auto[4], f1 = auto[5], f2 = auto[6], f3 = auto[7];
  const e0 = auto[8], e1 = auto[9], e2 = auto[10], e3 = auto[11];
  F[0] = 1;
  F[1] = 0;
  F[2] = 0;
  F[3] = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2], x3 = F[o + 3];
    let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    const c = cells[i];
    if (c !== 1) {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2, a3 = x3 & e3;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
      n3 = (x3 & g3) | (a3 << 1) | (a2 >>> 31);
    }
    if (c !== 2) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2, a3 = x3 & f3;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
      n3 |= (a3 << 1) | (a2 >>> 31);
    }
    const no = o + 4;
    F[no] = n0;
    F[no + 1] = n1;
    F[no + 2] = n2;
    F[no + 3] = n3;
    if ((n0 | n1 | n2 | n3) === 0) return false;
  }
  const no = n * 4;
  if (((F[no] & auto[12]) | (F[no + 1] & auto[13]) | (F[no + 2] & auto[14]) | (F[no + 3] & auto[15])) === 0) return false;
  B[no] = auto[12];
  B[no + 1] = auto[13];
  B[no + 2] = auto[14];
  B[no + 3] = auto[15];
  for (let i = n - 1; i >= 0; i--) {
    const o = i * 4;
    const y0 = B[o + 4], y1 = B[o + 5], y2 = B[o + 6], y3 = B[o + 7];
    let p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    const c = cells[i];
    const s0 = (y0 >>> 1) | (y1 << 31);
    const s1 = (y1 >>> 1) | (y2 << 31);
    const s2 = (y2 >>> 1) | (y3 << 31);
    const s3 = y3 >>> 1;
    if (c !== 1) {
      p0 = (y0 & g0) | (s0 & e0);
      p1 = (y1 & g1) | (s1 & e1);
      p2 = (y2 & g2) | (s2 & e2);
      p3 = (y3 & g3) | (s3 & e3);
    }
    if (c !== 2) {
      p0 |= s0 & f0;
      p1 |= s1 & f1;
      p2 |= s2 & f2;
      p3 |= s3 & f3;
    }
    B[o] = p0;
    B[o + 1] = p1;
    B[o + 2] = p2;
    B[o + 3] = p3;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2], x3 = F[o + 3];
    const y0 = B[o + 4], y1 = B[o + 5], y2 = B[o + 6], y3 = B[o + 7];
    let canFill = false;
    let canEmpty = false;
    const c = cells[i];
    if (c !== 2) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2, a3 = x3 & f3;
      canFill =
        ((a0 << 1) & y0) !== 0 ||
        (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 ||
        (((a2 << 1) | (a1 >>> 31)) & y2) !== 0 ||
        (((a3 << 1) | (a2 >>> 31)) & y3) !== 0;
    }
    if (c !== 1) {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2, a3 = x3 & e3;
      canEmpty =
        ((x0 & g0) & y0) !== 0 ||
        ((x1 & g1) & y1) !== 0 ||
        ((x2 & g2) & y2) !== 0 ||
        ((x3 & g3) & y3) !== 0 ||
        ((a0 << 1) & y0) !== 0 ||
        (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 ||
        (((a2 << 1) | (a1 >>> 31)) & y2) !== 0 ||
        (((a3 << 1) | (a2 >>> 31)) & y3) !== 0;
    }
    if (!canFill && !canEmpty) return false;
    out[i] = canFill && canEmpty ? 0 : canFill ? 1 : 2;
  }
  return true;
}

function lineAutoPartial(
  n: number,
  auto: Int32Array,
  cells: Int8Array,
  sc: AutoScratch,
  mode: number,
  vIdx: number,
  want: number,
): boolean {
  if (auto[20] === 3) return lineAutoPartial3(n, auto, cells, sc, mode, vIdx, want);
  const F = sc.F;
  const B = sc.B;
  const g0 = auto[0], g1 = auto[1], g2 = auto[2], g3 = auto[3];
  const f0 = auto[4], f1 = auto[5], f2 = auto[6], f3 = auto[7];
  const e0 = auto[8], e1 = auto[9], e2 = auto[10], e3 = auto[11];
  const upto = mode === 0 ? n : vIdx;
  F[0] = 1;
  F[1] = 0;
  F[2] = 0;
  F[3] = 0;
  for (let i = 0; i < upto; i++) {
    const o = i * 4;
    const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2], x3 = F[o + 3];
    let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    const c = cells[i];
    if (c !== 1) {
      const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2, a3 = x3 & e3;
      n0 = (x0 & g0) | (a0 << 1);
      n1 = (x1 & g1) | (a1 << 1) | (a0 >>> 31);
      n2 = (x2 & g2) | (a2 << 1) | (a1 >>> 31);
      n3 = (x3 & g3) | (a3 << 1) | (a2 >>> 31);
    }
    if (c !== 2) {
      const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2, a3 = x3 & f3;
      n0 |= a0 << 1;
      n1 |= (a1 << 1) | (a0 >>> 31);
      n2 |= (a2 << 1) | (a1 >>> 31);
      n3 |= (a3 << 1) | (a2 >>> 31);
    }
    const no = o + 4;
    F[no] = n0;
    F[no + 1] = n1;
    F[no + 2] = n2;
    F[no + 3] = n3;
    if ((n0 | n1 | n2 | n3) === 0) return mode === 1;
  }
  if (mode === 0) {
    const no = n * 4;
    return ((F[no] & auto[12]) | (F[no + 1] & auto[13]) | (F[no + 2] & auto[14]) | (F[no + 3] & auto[15])) !== 0;
  }
  const no = n * 4;
  B[no] = auto[12];
  B[no + 1] = auto[13];
  B[no + 2] = auto[14];
  B[no + 3] = auto[15];
  for (let i = n - 1; i > vIdx; i--) {
    const o = i * 4;
    const y0 = B[o + 4], y1 = B[o + 5], y2 = B[o + 6], y3 = B[o + 7];
    let p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    const c = cells[i];
    const s0 = (y0 >>> 1) | (y1 << 31);
    const s1 = (y1 >>> 1) | (y2 << 31);
    const s2 = (y2 >>> 1) | (y3 << 31);
    const s3 = y3 >>> 1;
    if (c !== 1) {
      p0 = (y0 & g0) | (s0 & e0);
      p1 = (y1 & g1) | (s1 & e1);
      p2 = (y2 & g2) | (s2 & e2);
      p3 = (y3 & g3) | (s3 & e3);
    }
    if (c !== 2) {
      p0 |= s0 & f0;
      p1 |= s1 & f1;
      p2 |= s2 & f2;
      p3 |= s3 & f3;
    }
    B[o] = p0;
    B[o + 1] = p1;
    B[o + 2] = p2;
    B[o + 3] = p3;
    if ((p0 | p1 | p2 | p3) === 0) return true;
  }
  const o = vIdx * 4;
  const x0 = F[o], x1 = F[o + 1], x2 = F[o + 2], x3 = F[o + 3];
  const y0 = B[o + 4], y1 = B[o + 5], y2 = B[o + 6], y3 = B[o + 7];
  let canFill = false;
  let canEmpty = false;
  const c = cells[vIdx];
  if (c !== 2) {
    const a0 = x0 & f0, a1 = x1 & f1, a2 = x2 & f2, a3 = x3 & f3;
    canFill =
      ((a0 << 1) & y0) !== 0 ||
      (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 ||
      (((a2 << 1) | (a1 >>> 31)) & y2) !== 0 ||
      (((a3 << 1) | (a2 >>> 31)) & y3) !== 0;
  }
  if (c !== 1) {
    const a0 = x0 & e0, a1 = x1 & e1, a2 = x2 & e2, a3 = x3 & e3;
    canEmpty =
      ((x0 & g0) & y0) !== 0 ||
      ((x1 & g1) & y1) !== 0 ||
      ((x2 & g2) & y2) !== 0 ||
      ((x3 & g3) & y3) !== 0 ||
      ((a0 << 1) & y0) !== 0 ||
      (((a1 << 1) | (a0 >>> 31)) & y1) !== 0 ||
      (((a2 << 1) | (a1 >>> 31)) & y2) !== 0 ||
      (((a3 << 1) | (a2 >>> 31)) & y3) !== 0;
  }
  if (!canFill && !canEmpty) return true;
  return want === 1 ? canFill && !canEmpty : canEmpty && !canFill;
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
  auto: Int32Array;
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
const SHRINK_CAP = 8000;
const SHRINK_THRESHOLD = 10;

class Solver {
  private w: number;
  private h: number;
  private nVars: number;
  private lines: Line[] = [];
  private varRow: Int32Array;
  private varCol: Int32Array;
  private posRow: Int32Array;
  private posCol: Int32Array;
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
  private fillProb: Float64Array;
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
  private bsScratch: AutoScratch;
  private lineCells: Int8Array;
  private forcedBuf: Int8Array;
  private lineQueue: number[] = [];
  private inQueue: Uint8Array;
  work = 0;
  conflicts = 0;
  dbgLine = 0;
  dbgShrink = 0;
  dbgHit = 0;
  dbgShrinkHit = 0;
  dbgDecisions = 0;
  private minUnknowns: number;
  private unknowns: number;
  private conflictLine = -1;
  private conflictClause = -1;
  private shrinkBudget = 0;
  private lcCap = 1 << 20;
  private lcH1 = new Int32Array(this.lcCap);
  private lcH2 = new Int32Array(this.lcCap);
  private lcLi = new Int32Array(this.lcCap);
  private lcOff = new Int32Array(this.lcCap);
  private lcLen = new Int32Array(this.lcCap);
  private lcNull = new Uint8Array(this.lcCap);
  private lcUsed = new Uint8Array(this.lcCap);
  private lcCount = 0;
  private lcArena = new Int32Array(1 << 20);
  private lcArenaLen = 0;
  private scCap = 1 << 21;
  private scH1 = new Int32Array(this.scCap);
  private scH2 = new Int32Array(this.scCap);
  private scMeta = new Int32Array(this.scCap);
  private scVal = new Uint8Array(this.scCap);
  private scUsed = new Uint8Array(this.scCap);
  private scCount = 0;
  private workBudget = 0;
  private lubyIdx = 0;
  private conflictsAtRestart = 0;
  private reduceAt = 20000;
  private solved = false;
  private started = false;

  constructor(p: Puzzle) {
    this.w = p.width;
    this.h = p.height;
    const { width: w, height: h } = p;
    this.nVars = w * h;
    for (let y = 0; y < h; y++) {
      const cells = new Int32Array(w);
      for (let x = 0; x < w; x++) cells[x] = y * w + x;
      this.lines.push({ cells, blocks: p.rows[y], n: w, auto: buildAuto(p.rows[y]) });
    }
    for (let x = 0; x < w; x++) {
      const cells = new Int32Array(h);
      for (let y = 0; y < h; y++) cells[y] = y * w + x;
      this.lines.push({ cells, blocks: p.cols[x], n: h, auto: buildAuto(p.cols[x]) });
    }
    this.varRow = new Int32Array(this.nVars);
    this.varCol = new Int32Array(this.nVars);
    this.posRow = new Int32Array(this.nVars);
    this.posCol = new Int32Array(this.nVars);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        this.varRow[y * w + x] = y;
        this.varCol[y * w + x] = h + x;
        this.posRow[y * w + x] = x;
        this.posCol[y * w + x] = y;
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
        seed = (seed + 0x9e3779b9) | 0;
        let z = seed;
        z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
        z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
        return (z ^ (z >>> 16)) | 0;
      };
      for (let i = 0; i < this.nVars * 2; i++) {
        this.rand1[i] = rnd();
        this.rand2[i] = rnd();
      }
    }
    this.lines.forEach((l, i) => {
      this.lineUnknowns[i] = l.n;
    });
    this.val = new Int8Array(this.nVars);
    this.level = new Int32Array(this.nVars);
    this.trailPos = new Int32Array(this.nVars);
    this.reasonLine = new Int32Array(this.nVars).fill(-1);
    this.reasonClause = new Int32Array(this.nVars).fill(-1);
    this.activity = new Float64Array(this.nVars);
    this.fillProb = new Float64Array(this.nVars).fill(0.5);
    this.phase = new Int8Array(this.nVars).fill(1);
    this.seen = new Uint8Array(this.nVars);
    this.watchers = Array.from({ length: this.nVars * 2 }, () => []);
    const maxN = Math.max(w, h);
    this.bsScratch = makeAutoScratch(maxN);
    this.lineCells = new Int8Array(maxN);
    this.forcedBuf = new Int8Array(maxN);
    this.inQueue = new Uint8Array(this.lines.length);
    this.minUnknowns = this.nVars;
    this.unknowns = this.nVars;
    this.initActivity();
  }

  private initActivity(): void {
    const cap = 1e12;
    const rowP = new Float64Array(this.nVars).fill(0.5);
    const colP = new Float64Array(this.nVars).fill(0.5);
    this.lines.forEach((line, li) => {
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
      const G = new Float64Array((k + 1) * W);
      for (let i = 0; i <= n; i++) G[k * W + i] = 1;
      for (let j = k - 1; j >= 0; j--) {
        const b = blocks[j];
        for (let i = n; i >= 0; i--) {
          let v = i < n ? G[j * W + i + 1] : 0;
          if (i + b <= n) v += i + b === n ? G[(j + 1) * W + n] : G[(j + 1) * W + i + b + 1];
          G[j * W + i] = Math.min(v, cap);
        }
      }
      const placements = Math.max(1, F[k * W + n]);
      const add = 1 / Math.min(placements, 4096);
      const probs = new Float64Array(n);
      for (let j = 0; j < k; j++) {
        const b = blocks[j];
        for (let s = 0; s + b <= n; s++) {
          const prefix = s === 0 ? F[j * W] : F[j * W + s - 1];
          const suffix = s + b === n ? G[(j + 1) * W + n] : G[(j + 1) * W + s + b + 1];
          const ways = Math.min(prefix * suffix, cap);
          for (let c = s; c < s + b; c++) probs[c] += ways;
        }
      }
      for (let i = 0; i < n; i++) {
        const v = line.cells[i];
        this.activity[v] += add;
        const p = Math.min(0.999, Math.max(0.001, probs[i] / placements));
        if (li < this.h) rowP[v] = p;
        else colP[v] = p;
      }
    });
    for (let v = 0; v < this.nVars; v++) {
      const rp = rowP[v];
      const cp = colP[v];
      const num = rp * cp;
      const den = num + (1 - rp) * (1 - cp);
      this.fillProb[v] = den > 0 ? num / den : 0.5;
      this.phase[v] = this.fillProb[v] >= 0.5 ? 1 : -1;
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

  private analyzeLine(li: number): boolean {
    const line = this.lines[li];
    const { cells, n } = line;
    this.work++;
    this.dbgLine++;
    const h1 = this.lineHash1[li];
    const h2 = this.lineHash2[li];
    const mask = this.lcCap - 1;
    let slot = (h1 ^ Math.imul(h2, 0x85ebca6b) ^ Math.imul(li + 1, 0x27d4eb2d)) & mask;
    while (this.lcUsed[slot]) {
      if (this.lcLi[slot] === li && this.lcH1[slot] === h1 && this.lcH2[slot] === h2) break;
      slot = (slot + 1) & mask;
    }
    if (this.lcUsed[slot]) {
      this.dbgHit++;
      if (this.lcNull[slot]) {
        this.conflictLine = li;
        return false;
      }
      const off = this.lcOff[slot];
      const len = this.lcLen[slot];
      const arena = this.lcArena;
      for (let t = 0; t < len; t++) {
        const code = arena[off + t];
        const v = cells[code >> 1];
        if (this.val[v] === 0) this.assign(v, (code & 1) === 0 ? 1 : -1, li, -1);
      }
      return true;
    }
    const lc = this.lineCells;
    for (let i = 0; i < n; i++) {
      const v = this.val[cells[i]];
      lc[i] = v === 0 ? 0 : v === 1 ? 1 : 2;
    }
    const ok = lineAuto(n, line.auto, lc, this.bsScratch, this.forcedBuf);
    if (this.lcCount > this.lcCap * 0.7) {
      this.lcUsed.fill(0);
      this.lcCount = 0;
      this.lcArenaLen = 0;
      slot = (h1 ^ Math.imul(h2, 0x85ebca6b) ^ Math.imul(li + 1, 0x27d4eb2d)) & mask;
      while (this.lcUsed[slot]) slot = (slot + 1) & mask;
    }
    this.lcUsed[slot] = 1;
    this.lcLi[slot] = li;
    this.lcH1[slot] = h1;
    this.lcH2[slot] = h2;
    this.lcCount++;
    if (!ok) {
      this.lcNull[slot] = 1;
      this.lcLen[slot] = 0;
      this.conflictLine = li;
      return false;
    }
    this.lcNull[slot] = 0;
    let cnt = 0;
    for (let i = 0; i < n; i++) if (this.forcedBuf[i]) cnt++;
    if (this.lcArenaLen + cnt > this.lcArena.length) {
      const bigger = new Int32Array(Math.max(this.lcArena.length * 2, this.lcArenaLen + cnt));
      bigger.set(this.lcArena);
      this.lcArena = bigger;
    }
    const off = this.lcArenaLen;
    let wpos = off;
    for (let i = 0; i < n; i++) {
      const f = this.forcedBuf[i];
      if (f) this.lcArena[wpos++] = i * 2 + (f === 1 ? 0 : 1);
    }
    this.lcArenaLen = wpos;
    this.lcOff[slot] = off;
    this.lcLen[slot] = cnt;
    for (let t = 0; t < cnt; t++) {
      const code = this.lcArena[off + t];
      const v = cells[code >> 1];
      if (this.val[v] === 0) this.assign(v, (code & 1) === 0 ? 1 : -1, li, -1);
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

  private shrinkTest(li: number, v: number, lits: number[], skipStart = -1, skipEnd = -1): boolean {
    const line = this.lines[li];
    const lc = this.lineCells;
    lc.fill(0, 0, line.n);
    let h1 = 0;
    let h2 = 0;
    const pos = li < this.h ? this.posRow : this.posCol;
    for (let t = 0; t < lits.length; t++) {
      if (t >= skipStart && t < skipEnd) continue;
      const l = lits[t];
      lc[pos[l >> 1]] = (l & 1) === 1 ? 1 : 2;
      h1 ^= this.rand1[l ^ 1];
      h2 ^= this.rand2[l ^ 1];
    }
    this.shrinkBudget--;
    this.work++;
    this.dbgShrink++;
    const idx = v < 0 ? -1 : pos[v];
    const want = v < 0 ? 0 : this.val[v] === 1 ? 1 : 2;
    const meta = li * 512 + (idx + 1) * 4 + want;
    const mask = this.scCap - 1;
    let slot = (h1 ^ Math.imul(h2, 0x85ebca6b) ^ Math.imul(meta + 1, 0x27d4eb2d)) & mask;
    while (this.scUsed[slot]) {
      if (this.scMeta[slot] === meta && this.scH1[slot] === h1 && this.scH2[slot] === h2) {
        this.dbgShrinkHit++;
        return this.scVal[slot] === 1;
      }
      slot = (slot + 1) & mask;
    }
    const res =
      v < 0
        ? !lineAutoPartial(line.n, line.auto, lc, this.bsScratch, 0, -1, 0)
        : lineAutoPartial(line.n, line.auto, lc, this.bsScratch, 1, idx, want);
    if (this.scCount > this.scCap * 0.7) {
      this.scUsed.fill(0);
      this.scCount = 0;
      slot = (h1 ^ Math.imul(h2, 0x85ebca6b) ^ Math.imul(meta + 1, 0x27d4eb2d)) & mask;
      while (this.scUsed[slot]) slot = (slot + 1) & mask;
    }
    this.scUsed[slot] = 1;
    this.scMeta[slot] = meta;
    this.scH1[slot] = h1;
    this.scH2[slot] = h2;
    this.scVal[slot] = res ? 1 : 0;
    this.scCount++;
    return res;
  }

  private shrinkLits(li: number, v: number, lits: number[], isConflict: boolean): number[] {
    const cur = lits.slice();
    let chunk = Math.max(1, Math.floor(cur.length / 2));
    while (chunk >= 1 && this.shrinkBudget > 0) {
      let i = 0;
      let removed = false;
      while (i < cur.length && this.shrinkBudget > 0) {
        const end = Math.min(cur.length, i + chunk);
        if (cur.length - (end - i) > 0 && this.shrinkTest(li, isConflict ? -1 : v, cur, i, end)) {
          cur.splice(i, end - i);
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
    const top: number[] = [];
    const act = this.activity;
    for (let v = 0; v < this.nVars; v++) {
      if (this.val[v] !== 0) continue;
      const a = act[v];
      if (top.length >= PROBE_CANDIDATES && a <= act[top[top.length - 1]]) continue;
      let lo = 0;
      let hi = top.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (act[top[mid]] >= a) lo = mid + 1;
        else hi = mid;
      }
      top.splice(lo, 0, v);
      if (top.length > PROBE_CANDIDATES) top.length = PROBE_CANDIDATES;
    }
    return top;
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
      }
      const score = gains[0] * gains[1] + gains[0] + gains[1];
      if (!best || score > best.score) best = { v, value: this.phase[v], score };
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
    if (!this.started) {
      this.started = true;
      for (let li = 0; li < this.lines.length; li++) this.enqueueLine(li);
    }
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
        if (this.conflicts - this.conflictsAtRestart >= 100 * this.luby(this.lubyIdx)) {
          this.lubyIdx++;
          this.conflictsAtRestart = this.conflicts;
          this.cancelUntil(0);
        }
        if (this.learnts.length >= this.reduceAt) {
          this.reduceDB();
          this.reduceAt = Math.floor(this.reduceAt * 1.1) + 500;
        }
        if (this.work >= workBudget) {
          return { ok: false, work: this.work, conflicts: this.conflicts, minU: this.minUnknowns };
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
        this.dbgDecisions++;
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

const TOTAL_WORK = 16600000;
const SMALL_CAP = 600000;
const PROBE_WORK = 200000;
const FOCUS_WORK = 4000000;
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

const byConflicts = large
  .filter(({ id }) => !results.get(id)?.ok)
  .sort((a, b) => {
    const ra = results.get(a.id) as SolveResult;
    const rb = results.get(b.id) as SolveResult;
    return rb.conflicts - ra.conflicts || ra.minU - rb.minU;
  });

for (const { id, puzzle } of byConflicts.slice(0, 2)) {
  if (remaining <= 100000) break;
  run(id, puzzle, Math.min(FOCUS_WORK, remaining));
}

const byMinU = large
  .filter(({ id }) => !results.get(id)?.ok)
  .sort((a, b) => {
    const ra = results.get(a.id) as SolveResult;
    const rb = results.get(b.id) as SolveResult;
    return ra.minU - rb.minU || rb.conflicts - ra.conflicts;
  });

for (const { id, puzzle } of byMinU) {
  if (remaining <= 100000) break;
  run(id, puzzle, remaining);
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
