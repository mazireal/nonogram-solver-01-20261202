# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mazireal/nonogram-solver-01-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mazireal/nonogram-solver-01-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

It solves each line exactly with a block-placement dynamic program (forward and
backward feasibility plus completion counts), propagates forced cells to a fixed
point, and searches with failed-literal probing and branching on the line with
the fewest completions. Work is budgeted by line-analysis count rather than the
clock, so repeated runs write identical output.

Run with Node 22: `node main.ts` reads puzzles from `/input/<id>/puzzle.txt`
(or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt`.
