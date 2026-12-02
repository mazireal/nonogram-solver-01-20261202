// Nonogram solver: GAC line propagation with CDCL learning, compiled to
// WebAssembly from C. Work is budgeted by solver work units (line analyses
// plus reason-shrink tests), never by the clock, so two executions write
// identical bytes. Large puzzles get a short probe run first; the remaining
// work budget is then spent on the most promising unsolved puzzles.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FILLED = 1;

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

const wasmBytes = readFileSync(new URL('./solver.wasm', import.meta.url));
const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {});
const ex = instance.exports;

function runSolver(puzzle, workBudget) {
  const input = [puzzle.width, puzzle.height];
  for (const r of puzzle.rows) input.push(r.length, ...r);
  for (const c of puzzle.cols) input.push(c.length, ...c);
  ex.reset();
  const ptr = ex.alloc(input.length * 4);
  new Int32Array(ex.memory.buffer).set(input, ptr / 4);
  const ok = ex.solve(ptr, 400000, workBudget, 0);
  const grid = new Int8Array(ex.memory.buffer, ex.gridPtr(), puzzle.width * puzzle.height).slice();
  return {
    ok: ok === 1,
    work: Number(ex.workDone()),
    conflicts: Number(ex.conflictsDone()),
    minU: ex.minUnknownsDone(),
    grid,
  };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);

const TOTAL_WORK = 6400000;
const PROBE_WORK = 500000;
let remaining = TOTAL_WORK;
const results = new Map();

for (const { id, puzzle } of puzzles) {
  const area = puzzle.width * puzzle.height;
  if (area >= 2500) continue;
  const r = runSolver(puzzle, Math.min(600000, remaining));
  results.set(id, r);
  remaining -= r.work;
}

const large = puzzles.filter(({ puzzle }) => puzzle.width * puzzle.height >= 2500);
for (const { id, puzzle } of large) {
  if (remaining <= 0) {
    results.set(id, { ok: false, work: 0, conflicts: 0, minU: puzzle.width * puzzle.height, grid: new Int8Array(puzzle.width * puzzle.height) });
    continue;
  }
  const r = runSolver(puzzle, Math.min(PROBE_WORK, remaining));
  results.set(id, r);
  remaining -= r.work;
}

const unsolved = large
  .filter(({ id }) => !results.get(id).ok)
  .sort((a, b) => {
    const ra = results.get(a.id);
    const rb = results.get(b.id);
    const ka = ra.work > 0 ? ra.conflicts / ra.work : 0;
    const kb = rb.work > 0 ? rb.conflicts / rb.work : 0;
    return kb - ka || ra.minU - rb.minU;
  });

for (const { id, puzzle } of unsolved) {
  if (remaining <= 100000) break;
  const r = runSolver(puzzle, remaining);
  results.set(id, r);
  remaining -= r.work;
}

for (const { id, puzzle } of puzzles) {
  const { grid } = results.get(id);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
