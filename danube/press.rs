use std::collections::HashMap;
use std::io::{self, Read, Write};

type V = [f32; 3];
const STEEL: f32 = 200_000.0;
const POISSON: f32 = 0.3;
const DENSITY: f32 = 7.85e-9;
const STEP: f32 = 2e-5;
const BOTH_WAYS: f32 = 2.0;

fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn add(a: V, b: V) -> V { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn mul(a: V, k: f32) -> V { [a[0] * k, a[1] * k, a[2] * k] }
fn dot(a: V, b: V) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn len(a: V) -> f32 { dot(a, a).sqrt() }

struct Edge { a: usize, b: usize, rest: f32, first: f32, soft: f32 }
struct Fold { p: [usize; 4], rest: f32, first: f32, soft: f32, limit: f32 }
struct Pair { a: usize, b: usize, low: f32, high: f32 }
struct Hit { line: Vec<V>, by: V, radius: f32 }

fn fold(x: [V; 4]) -> Option<(f32, [V; 4])> {
    let e = sub(x[3], x[2]);
    let size = len(e);
    let n1 = cross(sub(x[2], x[0]), sub(x[3], x[0]));
    let n2 = cross(sub(x[3], x[1]), sub(x[2], x[1]));
    let (s1, s2) = (dot(n1, n1), dot(n2, n2));
    if size < 1e-9 || s1 < 1e-12 || s2 < 1e-12 { return None; }
    let (u1, u2) = (mul(n1, 1.0 / s1), mul(n2, 1.0 / s2));
    let (h1, h2) = (mul(n1, 1.0 / s1.sqrt()), mul(n2, 1.0 / s2.sqrt()));
    let angle = dot(cross(h1, h2), mul(e, 1.0 / size)).atan2(dot(h1, h2));
    let g0 = mul(u1, -size);
    let g1 = mul(u2, -size);
    let g2 = add(mul(u1, -dot(sub(x[0], x[3]), e) / size), mul(u2, -dot(sub(x[1], x[3]), e) / size));
    let g3 = add(mul(u1, -dot(sub(x[2], x[0]), e) / size), mul(u2, -dot(sub(x[2], x[1]), e) / size));
    Some((angle, [g0, g1, g2, g3]))
}

fn wrap(a: f32) -> f32 {
    let turn = std::f32::consts::TAU;
    if a > turn / 2.0 { a - turn } else if a < -turn / 2.0 { a + turn } else { a }
}

fn near_line(p: V, line: &[V], shift: V) -> V {
    let mut best = (f32::MAX, [0.0; 3]);
    let last = line.len().max(2) - 1;
    for k in 0..last {
        let a = add(line[k], shift);
        let b = add(line[(k + 1).min(line.len() - 1)], shift);
        let d = sub(b, a);
        let t = (dot(sub(p, a), d) / dot(d, d).max(1e-12)).clamp(0.0, 1.0);
        let gap = sub(p, add(a, mul(d, t)));
        if dot(gap, gap) < best.0 { best = (dot(gap, gap), gap); }
    }
    best.1
}

fn order(n: usize, k: usize, forward: bool) -> usize { if forward { k } else { n - 1 - k } }

fn pull_edges(x: &mut [V], w: &[f32], edges: &mut [Edge], inv: f32, forward: bool, give: bool) {
    let n = edges.len();
    for k in 0..n {
        let e = &mut edges[order(n, k, forward)];
        let d = sub(x[e.a], x[e.b]);
        let size = len(d).max(1e-9);
        let c = size - e.rest;
        let bend = 0.004 * e.first;
        if give && c.abs() > bend {
            e.rest = (e.rest + 0.2 * (c.abs() - bend) * c.signum()).clamp(e.first * 0.96, e.first * 1.04);
        }
        let pull = (size - e.rest) / (w[e.a] + w[e.b] + BOTH_WAYS * e.soft * inv) / size;
        x[e.a] = sub(x[e.a], mul(d, pull * w[e.a]));
        x[e.b] = add(x[e.b], mul(d, pull * w[e.b]));
    }
}

fn turn_folds(x: &mut [V], w: &[f32], folds: &mut [Fold], inv: f32, forward: bool) {
    let n = folds.len();
    for k in 0..n {
        let s = &mut folds[order(n, k, forward)];
        let p = s.p;
        if let Some((angle, g)) = fold([x[p[0]], x[p[1]], x[p[2]], x[p[3]]]) {
            let c = wrap(angle - s.rest);
            if forward && c.abs() > s.limit { s.rest = wrap(s.rest + (c.abs() - s.limit) * c.signum()); }
            let c = wrap(angle - s.rest);
            let total: f32 = (0..4).map(|i| w[p[i]] * dot(g[i], g[i])).sum::<f32>() + BOTH_WAYS * s.soft * inv;
            for i in 0..4 { x[p[i]] = sub(x[p[i]], mul(g[i], c / total * w[p[i]])); }
        }
    }
}

fn hold_pairs(sheets: &mut [Sheet], home: &[(usize, usize)], pairs: &[Pair], forward: bool) {
    let n = pairs.len();
    for k in 0..n {
        let s = &pairs[order(n, k, forward)];
        let ((sa, a), (sb, b)) = (home[s.a], home[s.b]);
        let (wa, wb) = (sheets[sa].w[a], sheets[sb].w[b]);
        let d = sub(sheets[sa].x[a], sheets[sb].x[b]);
        let size = len(d).max(1e-9);
        let c = if size > s.high { size - s.high } else if size < s.low { size - s.low } else { continue };
        let pull = c / (wa + wb) / size;
        sheets[sa].x[a] = sub(sheets[sa].x[a], mul(d, pull * wa));
        sheets[sb].x[b] = add(sheets[sb].x[b], mul(d, pull * wb));
    }
}

struct Sheet { x: Vec<V>, old: Vec<V>, rest: Vec<V>, room: Vec<V>, speed: Vec<V>, w: Vec<f32>, edges: Vec<Edge>, folds: Vec<Fold> }

impl Sheet {
    fn begin(&mut self, inv: f32, keep: f32, give: bool) {
        for i in 0..self.x.len() {
            self.old[i] = self.x[i];
            self.x[i] = add(self.x[i], mul(self.speed[i], keep * STEP));
        }
        pull_edges(&mut self.x, &self.w, &mut self.edges, inv, true, give);
        turn_folds(&mut self.x, &self.w, &mut self.folds, inv, true);
    }

    fn finish(&mut self, inv: f32) {
        turn_folds(&mut self.x, &self.w, &mut self.folds, inv, false);
        pull_edges(&mut self.x, &self.w, &mut self.edges, inv, false, false);
        for i in 0..self.x.len() {
            for k in 0..3 { self.x[i][k] = self.x[i][k].clamp(self.rest[i][k] - self.room[i][k], self.rest[i][k] + self.room[i][k]); }
            self.speed[i] = mul(sub(self.x[i], self.old[i]), 1.0 / STEP);
        }
    }
}

fn together(sheets: &mut [Sheet], share: usize, work: impl Fn(&mut Sheet) + Sync) {
    if sheets.len() == 1 { return work(&mut sheets[0]); }
    std::thread::scope(|scope| {
        for group in sheets.chunks_mut(share) {
            let work = &work;
            scope.spawn(move || group.iter_mut().for_each(work));
        }
    });
}

fn push_out(x: &mut [V], hits: &[Hit], reach: f32) {
    for h in hits {
        let shift = mul(h.by, reach);
        for p in x.iter_mut() {
            let gap = near_line(*p, &h.line, shift);
            let far = dot(gap, gap);
            if far < h.radius * h.radius {
                let far = far.sqrt().max(1e-6);
                *p = add(*p, mul(gap, (h.radius - far) / far));
            }
        }
    }
}

struct Input { bytes: Vec<u8>, at: usize }
impl Input {
    fn take(&mut self) -> [u8; 4] { let b = self.bytes[self.at..self.at + 4].try_into().unwrap(); self.at += 4; b }
    fn int(&mut self) -> usize { u32::from_le_bytes(self.take()) as usize }
    fn num(&mut self) -> f32 { f32::from_le_bytes(self.take()) }
    fn vec(&mut self) -> V { [self.num(), self.num(), self.num()] }
}

fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let mut f = Input { bytes, at: 0 };
    let (nv, nt, nx, np, nh, ns) = (f.int(), f.int(), f.int(), f.int(), f.int(), f.int());
    let (steps, yields) = (f.int(), f.num());
    let starts: Vec<usize> = (0..ns).map(|_| f.int()).collect();
    let rest: Vec<V> = (0..nv).map(|_| f.vec()).collect();
    let thick: Vec<f32> = (0..nv).map(|_| f.num()).collect();
    let room: Vec<V> = (0..nv).map(|_| f.vec()).collect();
    let tris: Vec<[usize; 3]> = (0..nt).map(|_| [f.int(), f.int(), f.int()]).collect();
    let extra: Vec<[usize; 2]> = (0..nx).map(|_| [f.int(), f.int()]).collect();
    let pairs: Vec<Pair> = (0..np).map(|_| Pair { a: f.int(), b: f.int(), low: f.num(), high: f.num() }).collect();
    let hits: Vec<Hit> = (0..nh).map(|_| {
        let n = f.int();
        Hit { radius: f.num(), by: f.vec(), line: (0..n).map(|_| f.vec()).collect() }
    }).collect();

    let mut mass = vec![0f32; nv];
    let mut wings: HashMap<(usize, usize), Vec<(usize, f32)>> = HashMap::new();
    for t in &tris {
        let area = len(cross(sub(rest[t[1]], rest[t[0]]), sub(rest[t[2]], rest[t[0]]))) / 2.0;
        for k in 0..3 {
            mass[t[k]] += area * thick[t[k]] * DENSITY / 3.0;
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            wings.entry((a.min(b), a.max(b))).or_default().push((c, area));
        }
    }
    let w: Vec<f32> = mass.iter().map(|m| if *m > 0.0 { 1.0 / m } else { 0.0 }).collect();
    let mut keys: Vec<_> = wings.keys().copied().collect();
    keys.sort();
    let mut edges = Vec::new();
    let mut folds = Vec::new();
    for key in keys {
        let side = &wings[&key];
        let (a, b) = key;
        let size = len(sub(rest[a], rest[b])).max(1e-6);
        let area: f32 = side.iter().map(|s| s.1).sum();
        let t = (thick[a] + thick[b]) / 2.0;
        edges.push(Edge { a, b, rest: size, first: size, soft: size * size / (STEEL * t * area) });
        if side.len() == 2 && side[0].0 != side[1].0 {
            let p = [side[0].0, side[1].0, a, b];
            if let Some((angle, _)) = fold([rest[p[0]], rest[p[1]], rest[a], rest[b]]) {
                let stiff = STEEL * t * t * t / (12.0 * (1.0 - POISSON * POISSON));
                let limit = 2.0 * yields / t * area / size;
                folds.push(Fold { p, rest: angle, first: angle, soft: area / (stiff * size * size), limit });
            }
        }
    }
    for e in &extra {
        let size = len(sub(rest[e[0]], rest[e[1]])).max(1e-6);
        let t = (thick[e[0]] + thick[e[1]]) / 2.0;
        edges.push(Edge { a: e[0], b: e[1], rest: size, first: size, soft: 2.0 / (STEEL * t) });
    }

    let mut home = vec![(0usize, 0usize); nv];
    let mut sheets: Vec<Sheet> = Vec::new();
    for (n, k) in starts.iter().enumerate() {
        let end = starts.get(n + 1).copied().unwrap_or(nv);
        for i in *k..end { home[i] = (n, i - k); }
        sheets.push(Sheet {
            x: rest[*k..end].to_vec(), old: rest[*k..end].to_vec(), rest: rest[*k..end].to_vec(),
            room: room[*k..end].to_vec(), w: w[*k..end].to_vec(), speed: vec![[0.0; 3]; end - k],
            edges: Vec::new(), folds: Vec::new(),
        });
    }
    for mut e in edges {
        let n = home[e.a].0;
        (e.a, e.b) = (home[e.a].1, home[e.b].1);
        sheets[n].edges.push(e);
    }
    for mut s in folds {
        let n = home[s.p[0]].0;
        s.p = s.p.map(|i| home[i].1);
        sheets[n].folds.push(s);
    }
    let inv = 1.0 / (STEP * STEP);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = sheets.len().div_ceil(cores);
    for step in 0..steps {
        let now = step as f32 / steps as f32;
        let ease = |t: f32| { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
        let reach = ease(now / 0.6) * (1.0 - ease((now - 0.62) / 0.13));
        let keep = (-STEP * if now < 0.62 { 150.0 } else { 900.0 }).exp();
        together(&mut sheets, share, |s| {
            if step > 0 { s.finish(inv); }
            s.begin(inv, keep, now > 0.02);
        });
        hold_pairs(&mut sheets, &home, &pairs, true);
        if reach > 0.0 { for s in &mut sheets { push_out(&mut s.x, &hits, reach); } }
        hold_pairs(&mut sheets, &home, &pairs, false);
    }
    together(&mut sheets, share, |s| s.finish(inv));

    let x: Vec<V> = sheets.iter().flat_map(|s| s.x.iter().copied()).collect();
    let speed: Vec<V> = sheets.iter().flat_map(|s| s.speed.iter().copied()).collect();
    let mut bent = Vec::with_capacity(nv);
    for s in &sheets {
        let mut much = vec![0f32; s.x.len()];
        for f in &s.folds {
            let turn = wrap(f.rest - f.first).abs() / f.limit;
            for k in 2..4 { much[f.p[k]] = much[f.p[k]].max(turn); }
        }
        bent.extend(much);
    }
    let mut out = Vec::with_capacity(nv * 16);
    for p in &x { for k in p { out.extend_from_slice(&k.to_le_bytes()); } }
    for b in &bent { out.extend_from_slice(&b.to_le_bytes()); }
    let still = speed.iter().map(|s| len(*s)).fold(0.0, f32::max);
    out.extend_from_slice(&still.to_le_bytes());
    io::stdout().write_all(&out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_slope_matches_measured_slope() {
        let x = [[-1.0, 0.2, 0.3], [1.1, 0.1, 0.5], [0.0, -1.0, 0.0], [0.1, 1.2, 0.1]];
        let (_, g) = fold(x).unwrap();
        for i in 0..4 {
            for k in 0..3 {
                let (mut a, mut b) = (x, x);
                a[i][k] -= 1e-2;
                b[i][k] += 1e-2;
                let real = (fold(b).unwrap().0 - fold(a).unwrap().0) / 2e-2;
                assert!((real - g[i][k]).abs() < 3e-3, "point {i} axis {k}: {real} against {}", g[i][k]);
            }
        }
    }
}
