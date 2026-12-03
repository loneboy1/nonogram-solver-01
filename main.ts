// Nonogram solver — written from scratch for the make.fun nonogram-solver-01
// competition. Plain JavaScript (Node 22 type-stripping safe), Node built-ins only.
//
// Algorithm:
//  1. Line solving by exact DP (forward/backward tables) over each row/column,
//     intersected to fix forced cells, iterated to a fixed point with a
//     dirty-line queue and per-line unknown counts (only dirty lines re-solve).
//  2. Probing: each unknown cell is tried both ways with propagation; a value
//     that contradicts is ruled out (the surviving trial's whole propagated
//     grid is adopted), and cells both trials agree on are fixed. Repeats
//     until a full pass moves nothing.
//  3. Search: branch on the line with the fewest feasible placements (>1),
//     counted by a capped DP. Every placement of that line is tried with full
//     propagation (lookahead): contradictions are discarded, a lone survivor
//     is forced, cells all survivors agree on are forced, otherwise DFS
//     recurses on the survivors, most-constrained first. If a line has too
//     many placements, branch on a single cell of it instead.
//  4. Deterministic work budgets (line solves + placement counts) per puzzle,
//     scaled by size. No clock, no randomness, no environment reads: two runs
//     produce identical bytes. Every instance always gets a well-formed grid,
//     even if the budget runs out (partial grid completed with '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  // Drop a single trailing empty line produced by the final newline.
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------
class Solver {
  constructor(puzzle, budget, probeCap) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.budget = budget;
    this.probeCap = probeCap;
    this.work = 0; // line solves + placement-count computations
    this.budgetHit = false;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of puzzle.rows) maxK = Math.max(maxK, c.length);
    for (const c of puzzle.cols) maxK = Math.max(maxK, c.length);
    this.maxL = maxL;
    this.maxK = maxK;
    // Reused scratch (single-threaded DFS: placements are materialised
    // before any trial reuses the scratch, so sharing is safe).
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.enumCur = new Int8Array(maxL);
  }

  // Forward/backward DP for `line` (length L) against `clue`. Returns false
  // if no arrangement fits. Fills this.fwd / this.bwd.
  _computeDP(line, L, clue) {
    const k = clue.length;
    const W1 = L + 1, W2 = L + 2;
    const fwd = this.fwd, bwd = this.bwd;
    const ep = this.emptyPref, fp = this.filledPref;
    // Scratch is reused across lines: entries the loops below never write
    // (fwd[j][0] for j>=1, bwd[j][L] for j<k) must be 0, as in a fresh
    // allocation, or stale 1s corrupt the tables and enumeration explodes.
    fwd.fill(0);
    bwd.fill(0);
    ep[0] = 0; fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && ep[i] - ep[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fp[L] - fp[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && ep[e] - ep[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // Exact line solve: writes forced cells into `out` (length L),
  // returns false on contradiction.
  solveLine(line, L, clue, out) {
    const k = clue.length;
    if (!this._computeDP(line, L, clue)) return false;
    const W1 = L + 1, W2 = L + 2;
    const fwd = this.fwd, bwd = this.bwd;
    const ep = this.emptyPref;
    const canEmpty = this.canEmpty, fillMark = this.fillMark;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const fbase = j * W1, bbase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (ep[s + len] - ep[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[fbase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[bbase + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++; fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0, e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of feasible placements of `line` against `clue`, capped at cap+1.
  countPlacements(line, L, clue, cap) {
    this.work++;
    if (this.work > this.budget) this.budgetHit = true;
    const k = clue.length;
    const W1 = L + 1;
    const cnt = this.cnt;
    const ep = this.emptyPref, fp = this.filledPref;
    ep[0] = 0; fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) cnt[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1, prev = (j - 1) * W1;
      cnt[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && ep[i] - ep[s] === 0) {
          let contrib = 0;
          if (j === 1) contrib = fp[s] === 0 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED) contrib = cnt[prev + s - 1];
          v += contrib;
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * W1 + L];
  }

  // Enumerate all feasible placements (each an Int8Array of length L with
  // FILLED/EMPTY). Returns null when more than `maxOut` exist.
  enumeratePlacements(line, L, clue, maxOut) {
    const k = clue.length;
    if (!this._computeDP(line, L, clue)) return [];
    const W2 = L + 2;
    const bwd = this.bwd;
    const ep = this.emptyPref;
    const out = [];
    const cur = this.enumCur;
    cur.fill(EMPTY, 0, L);
    const dfs = (j, pos, needSep) => {
      if (out.length > maxOut) return;
      if (j === k) {
        if (bwd[k * W2 + pos] !== 1) return;
        out.push(Int8Array.from(cur.subarray(0, L)));
        return;
      }
      if (pos >= L) return;
      if (needSep) {
        if (line[pos] === FILLED) return;
        if (bwd[j * W2 + pos + 1] !== 1) return;
        cur[pos] = EMPTY;
        dfs(j, pos + 1, false);
        return;
      }
      // Leave pos empty.
      if (line[pos] !== FILLED && bwd[j * W2 + pos + 1] === 1) {
        cur[pos] = EMPTY;
        dfs(j, pos + 1, false);
        if (out.length > maxOut) return;
      }
      // Place block j at pos.
      const len = clue[j];
      const e = pos + len;
      if (e <= L && ep[e] - ep[pos] === 0) {
        const right = j === k - 1 ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (right) {
          for (let i = pos; i < e; i++) cur[i] = FILLED;
          dfs(j + 1, e, j !== k - 1);
          for (let i = pos; i < e; i++) cur[i] = EMPTY;
        }
      }
    };
    dfs(0, 0, false);
    return out.length > maxOut ? null : out;
  }

  // Propagate `grid` to a fixed point using dirty rows/cols.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, ru, cu, dirtyR, dirtyC) {
    const W = this.W, H = this.H;
    const lineBuf = this.lineBuf, lineOut = this.lineOut;
    for (;;) {
      let anyDirty = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        if (ru[y] === 0) continue;
        anyDirty = true;
        const base = y * W;
        for (let x = 0; x < W; x++) lineBuf[x] = grid[base + x];
        if (++this.work > this.budget) { this.budgetHit = true; return 'budget'; }
        if (!this.solveLine(lineBuf, W, this.rows[y], lineOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== lineBuf[x]) {
            grid[base + x] = lineOut[x];
            ru[y]--; cu[x]--;
            dirtyC[x] = 1;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        if (cu[x] === 0) continue;
        anyDirty = true;
        for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
        if (++this.work > this.budget) { this.budgetHit = true; return 'budget'; }
        if (!this.solveLine(lineBuf, H, this.cols[x], lineOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) {
            grid[y * W + x] = lineOut[y];
            ru[y]--; cu[x]--;
            dirtyR[y] = 1;
          }
        }
      }
      if (!anyDirty) break;
      let more = false;
      for (let y = 0; y < H; y++) if (dirtyR[y]) { more = true; break; }
      if (!more) for (let x = 0; x < W; x++) if (dirtyC[x]) { more = true; break; }
      if (!more) break;
    }
    for (let y = 0; y < H; y++) if (ru[y] > 0) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const W = this.W, H = this.H;
    const clueOf = (get, n) => {
      const out = [];
      let run = 0;
      for (let i = 0; i < n; i++) {
        if (get(i) === FILLED) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf((x) => grid[y * W + x], W), this.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(clueOf((y) => grid[y * W + x], H), this.cols[x])) return false;
    }
    return true;
  }

  // One trial: copy the grid, set `cell` to `value`, propagate from that
  // cell's row and column. Returns {status, grid, ru, cu}.
  trial(grid, ru, cu, cell, value) {
    const W = this.W, H = this.H;
    const g = grid.slice();
    const r2 = ru.slice(), c2 = cu.slice();
    const dR = new Uint8Array(H), dC = new Uint8Array(W);
    const y = (cell / W) | 0, x = cell % W;
    g[cell] = value;
    r2[y]--; c2[x]--;
    dR[y] = 1; dC[x] = 1;
    const st = this.propagate(g, r2, c2, dR, dC);
    return { status: st, grid: g, ru: r2, cu: c2 };
  }

  // Probing on `grid` (mutated in place, with ru/cu): try every unknown
  // cell both ways; rule out contradicting values, adopt the surviving
  // trial's grid, and fix cells both trials agree on. Passes until a full
  // pass moves nothing or the probe work cap is hit.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid, ru, cu) {
    const W = this.W, H = this.H;
    const probeStartWork = this.work;
    for (let pass = 0; ; pass++) {
      let moved = false;
      // Snapshot the unknown cells at the start of the pass.
      const cells = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      if (cells.length === 0) return this.verify(grid) ? 'solved' : 'contradiction';
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - probeStartWork > this.probeCap) return 'stuck';
        const a = this.trial(grid, ru, cu, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); ru.set(a.ru); cu.set(a.cu); return 'solved'; }
        if (this.budgetHit) return 'budget';
        const b = this.trial(grid, ru, cu, cell, EMPTY);
        if (b.status === 'solved') { grid.set(b.grid); ru.set(b.ru); cu.set(b.cu); return 'solved'; }
        if (this.budgetHit) return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid); ru.set(b.ru); cu.set(b.cu);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid); ru.set(a.ru); cu.set(a.cu);
          moved = true;
          continue;
        }
        // Both survive: fix the cells they agree on.
        let changed = false;
        const dR = new Uint8Array(H), dC = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            ru[(i / W) | 0]--; cu[i % W]--;
            dR[(i / W) | 0] = 1; dC[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const st = this.propagate(grid, ru, cu, dR, dC);
          if (st === 'solved') return 'solved';
          if (st === 'contradiction') return 'contradiction';
          if (st === 'budget') return 'budget';
        }
      }
      if (!moved) return 'stuck';
    }
  }

  // Pick the line to branch on: fewest feasible placements (>1) among the
  // lines with the fewest unknowns (at most 16 candidates scanned).
  // Returns {isRow, idx, count} or null when nothing is unknown.
  chooseLine(grid, ru, cu) {
    const W = this.W, H = this.H;
    const cands = [];
    for (let y = 0; y < H; y++) if (ru[y] > 0) cands.push({ isRow: true, idx: y, unk: ru[y] });
    for (let x = 0; x < W; x++) if (cu[x] > 0) cands.push({ isRow: false, idx: x, unk: cu[x] });
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    const CAP = 6;
    let best = null;
    const limit = Math.min(16, cands.length);
    for (let i = 0; i < limit; i++) {
      const c = cands[i];
      const L = c.isRow ? W : H;
      const clue = c.isRow ? this.rows[c.idx] : this.cols[c.idx];
      if (c.isRow) for (let x = 0; x < W; x++) this.lineBuf[x] = grid[c.idx * W + x];
      else for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + c.idx];
      const n = this.countPlacements(this.lineBuf, L, clue, CAP);
      if (this.budgetHit) return null;
      if (!best || n < best.count) best = { isRow: c.isRow, idx: c.idx, count: n };
      if (n <= 2) break; // cannot do better than 2 (1 would already be forced)
    }
    return best;
  }

  // Try each assignment (list of {cells, values}) on copies: propagate each,
  // return {solved} (a solved clone) or {survivors: [{grid, ru, cu, known}]}.
  trialAssignments(grid, ru, cu, assignments) {
    const W = this.W, H = this.H;
    const survivors = [];
    for (const a of assignments) {
      const g = grid.slice();
      const r2 = ru.slice(), c2 = cu.slice();
      const dR = new Uint8Array(H), dC = new Uint8Array(W);
      for (let i = 0; i < a.cells.length; i++) {
        const cell = a.cells[i], v = a.values[i];
        if (g[cell] === UNKNOWN) {
          g[cell] = v;
          r2[(cell / W) | 0]--; c2[cell % W]--;
          dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
        }
      }
      const st = this.propagate(g, r2, c2, dR, dC);
      if (st === 'solved') return { solved: g };
      if (st === 'budget') return { budget: true };
      if (st === 'stuck') {
        let known = 0;
        for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) known++;
        survivors.push({ grid: g, ru: r2, cu: c2, known });
      }
    }
    return { survivors };
  }

  // DFS with lookahead, on an already-propagated grid (dirty arrays say
  // which lines still need solving; empty at the root of a trial clone
  // means "already at a fixed point").
  dfs(grid, ru, cu, dirtyR, dirtyC) {
    const W = this.W, H = this.H;
    for (;;) {
      const st = this.propagate(grid, ru, cu, dirtyR, dirtyC);
      if (st === 'solved') return grid;
      if (st !== 'stuck') return null; // contradiction or budget
      const best = this.chooseLine(grid, ru, cu);
      if (!best) return null; // budget hit inside chooseLine
      const L = best.isRow ? W : H;
      const clue = best.isRow ? this.rows[best.idx] : this.cols[best.idx];
      if (best.isRow) for (let x = 0; x < W; x++) this.lineBuf[x] = grid[best.idx * W + x];
      else for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + best.idx];
      const lineCopy = Int8Array.from(this.lineBuf.subarray(0, L));
      const placements = this.enumeratePlacements(lineCopy, L, clue, 24);
      let assignments;
      if (placements === null || placements.length === 0) {
        // Too many placements (or none — none cannot happen after a clean
        // propagate): branch on a single cell of this line.
        let cell = -1;
        if (best.isRow) {
          for (let x = 0; x < W; x++) if (grid[best.idx * W + x] === UNKNOWN) { cell = best.idx * W + x; break; }
        } else {
          for (let y = 0; y < H; y++) if (grid[y * W + best.idx] === UNKNOWN) { cell = y * W + best.idx; break; }
        }
        if (cell < 0) return null;
        assignments = [
          { cells: [cell], values: Int8Array.of(FILLED) },
          { cells: [cell], values: Int8Array.of(EMPTY) },
        ];
      } else {
        assignments = placements.map((p) => {
          const cells = new Array(L), values = new Int8Array(L);
          if (best.isRow) {
            for (let x = 0; x < W; x++) { cells[x] = best.idx * W + x; values[x] = p[x]; }
          } else {
            for (let y = 0; y < H; y++) { cells[y] = y * W + best.idx; values[y] = p[y]; }
          }
          return { cells, values };
        });
      }
      const res = this.trialAssignments(grid, ru, cu, assignments);
      if (res.solved) return res.solved;
      if (res.budget) return null;
      const survivors = res.survivors;
      if (survivors.length === 0) return null;
      if (survivors.length === 1) {
        // Forced: adopt the survivor and keep looping (no recursion).
        grid.set(survivors[0].grid);
        ru.set(survivors[0].ru); cu.set(survivors[0].cu);
        dirtyR.fill(0); dirtyC.fill(0);
        continue;
      }
      // Cells every survivor agrees on are forced.
      let forced = 0;
      const dR = new Uint8Array(H), dC = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0].grid[i];
        if (v === UNKNOWN) continue;
        let all = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s].grid[i] !== v) { all = false; break; }
        }
        if (all) {
          grid[i] = v;
          ru[(i / W) | 0]--; cu[i % W]--;
          dR[(i / W) | 0] = 1; dC[i % W] = 1;
          forced++;
        }
      }
      if (forced > 0) {
        dirtyR.set(dR); dirtyC.set(dC);
        continue;
      }
      // Branch: most-constrained survivor first (most cells determined),
      // ties by trial order (deterministic).
      survivors.sort((a, b) => b.known - a.known);
      for (const s of survivors) {
        const eR = new Uint8Array(H), eC = new Uint8Array(W);
        const r = this.dfs(s.grid, s.ru, s.cu, eR, eC);
        if (r) return r;
        if (this.budgetHit) return null;
      }
      return null;
    }
  }

  solve() {
    const W = this.W, H = this.H;
    const grid = new Int8Array(W * H);
    const ru = new Int32Array(H).fill(W);
    const cu = new Int32Array(W).fill(H);
    const dR = new Uint8Array(H).fill(1);
    const dC = new Uint8Array(W).fill(1);
    const st0 = this.propagate(grid, ru, cu, dR, dC);
    if (st0 === 'solved') return grid;
    if (st0 === 'stuck') {
      const pst = this.probe(grid, ru, cu);
      if (pst === 'solved') return grid;
      if (pst === 'stuck') {
        const eR = new Uint8Array(H), eC = new Uint8Array(W);
        const solved = this.dfs(grid, ru, cu, eR, eC);
        if (solved) return solved;
      }
    }
    // Budget / search failure: return the line-solved partial grid
    // completed with '.'.
    return grid;
  }
}

function budgetFor(w, h) {
  const n = w * h;
  if (n <= 900) return { budget: 40000, probeCap: 20000 };
  if (n <= 2600) return { budget: 110000, probeCap: 85000 };
  return { budget: 60000, probeCap: 20000 };
}

function gridToText(grid, w, h) {
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids = [];
  try { ids = readdirSync(inputDir).sort(); } catch { return; }
  for (const id of ids) {
    let puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    } catch { continue; }
    let grid;
    try {
      const { budget, probeCap } = budgetFor(puzzle.width, puzzle.height);
      const solver = new Solver(puzzle, budget, probeCap);
      grid = solver.solve();
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridToText(grid, puzzle.width, puzzle.height));
  }
}

main();
