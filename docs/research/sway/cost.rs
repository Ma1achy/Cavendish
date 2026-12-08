//! Cost of one fixed step of a planar articulated-body solver with implicit joint springs, per piece.
//!
//!     rustc -O cost.rs -o /tmp/cost && /tmp/cost > results/cost.out.txt
//!
//! Gravity is zero in this loop (the flops are the same; a 10 000-piece chain under gravity falls over into NaN).
//! Criterion F of `CRITERIA.md`. The same three passes as `articulated.py` (Featherstone's ABA, planar spatial
//! algebra: 3-vectors and 3×3 matrices), for a chain of N pieces and for a branched tree (each piece has two
//! children until N is spent). It is a lower bound on the 3-D cost (6-vectors, 6×6): the note scales by the
//! flop ratio and says so. Single thread, one core of whatever machine this runs on; no data is shared.

use std::time::Instant;

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn mv(a: &M3, v: &V3) -> V3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}
fn mm(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}
fn tr(a: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[j][i];
        }
    }
    c
}

struct Tree {
    parent: Vec<usize>, // 0 = ground, bodies 1..=n
    d: Vec<[f64; 2]>,
    inertia: Vec<M3>,
    k: Vec<f64>,
    c: Vec<f64>,
}

fn x_mat(d: [f64; 2], q: f64) -> M3 {
    let (s, c) = (q.sin(), q.cos());
    // rot(-q) = [[c, s], [-s, c]]; translation part r * (-d_y, d_x)
    let t = [c * -d[1] + s * d[0], -s * -d[1] + c * d[0]];
    [[1.0, 0.0, 0.0], [t[0], c, s], [t[1], -s, c]]
}

impl Tree {
    fn new(n: usize, branched: bool) -> Tree {
        let mut parent = Vec::new();
        for i in 0..n {
            parent.push(if i == 0 { 0 } else if branched { (i + 1) / 2 } else { i });
        }
        let m = 1.0;
        let inertia = (0..n).map(|_| [[0.0833 + 0.25, 0.0, 0.5], [0.0, m, 0.0], [0.5, 0.0, m]]).collect();
        Tree { parent, d: vec![[0.5, 0.0]; n], inertia, k: vec![50.0; n], c: vec![0.5; n] }
    }

    fn accel(&self, q: &[f64], qd: &[f64], h: f64, qdd: &mut [f64], w: &mut Work) {
        let n = q.len();
        let s = [1.0, 0.0, 0.0];
        for i in 1..=n {
            w.x[i] = x_mat(self.d[i - 1], q[i - 1]);
            let p = self.parent[i - 1];
            let vp = mv(&w.x[i], &w.v[p]);
            w.v[i] = [vp[0] + qd[i - 1], vp[1], vp[2]];
            w.cc[i] = [0.0, qd[i - 1] * w.v[i][2], -qd[i - 1] * w.v[i][1]];
            w.ia[i] = self.inertia[i - 1];
            let iv = mv(&w.ia[i], &w.v[i]);
            let [om, vx, vy] = w.v[i];
            w.pa[i] = [vx * iv[2] - vy * iv[1], -om * iv[2], om * iv[1]];
        }
        for i in (1..=n).rev() {
            let u = mv(&w.ia[i], &s);
            w.u[i] = u;
            w.dd[i] = u[0] + h * self.c[i - 1] + h * h * self.k[i - 1];
            let tau = -self.k[i - 1] * q[i - 1] - self.c[i - 1] * qd[i - 1];
            w.uu[i] = tau - self.k[i - 1] * h * qd[i - 1] - w.pa[i][0];
            let p = self.parent[i - 1];
            if p != 0 {
                let mut ia = w.ia[i];
                for a in 0..3 {
                    for b in 0..3 {
                        ia[a][b] -= u[a] * u[b] / w.dd[i];
                    }
                }
                let ic = mv(&ia, &w.cc[i]);
                let pa = [
                    w.pa[i][0] + ic[0] + u[0] * w.uu[i] / w.dd[i],
                    w.pa[i][1] + ic[1] + u[1] * w.uu[i] / w.dd[i],
                    w.pa[i][2] + ic[2] + u[2] * w.uu[i] / w.dd[i],
                ];
                let xt = tr(&w.x[i]);
                let add = mm(&mm(&xt, &ia), &w.x[i]);
                for a in 0..3 {
                    for b in 0..3 {
                        w.ia[p][a][b] += add[a][b];
                    }
                }
                let pp = mv(&xt, &pa);
                for a in 0..3 {
                    w.pa[p][a] += pp[a];
                }
            }
        }
        w.a[0] = [0.0, 0.0, 0.0]; // gravity off: it changes no flop count and a tall chain would otherwise fall over and leave the range
        for i in 1..=n {
            let p = self.parent[i - 1];
            let ap = mv(&w.x[i], &w.a[p]);
            let ap = [ap[0] + w.cc[i][0], ap[1] + w.cc[i][1], ap[2] + w.cc[i][2]];
            let u = w.u[i];
            qdd[i - 1] = (w.uu[i] - (u[0] * ap[0] + u[1] * ap[1] + u[2] * ap[2])) / w.dd[i];
            w.a[i] = [ap[0] + qdd[i - 1], ap[1], ap[2]];
        }
    }
}

struct Work {
    x: Vec<M3>,
    v: Vec<V3>,
    cc: Vec<V3>,
    ia: Vec<M3>,
    pa: Vec<V3>,
    u: Vec<V3>,
    dd: Vec<f64>,
    uu: Vec<f64>,
    a: Vec<V3>,
}

fn work(n: usize) -> Work {
    Work {
        x: vec![[[0.0; 3]; 3]; n + 1],
        v: vec![[0.0; 3]; n + 1],
        cc: vec![[0.0; 3]; n + 1],
        ia: vec![[[0.0; 3]; 3]; n + 1],
        pa: vec![[0.0; 3]; n + 1],
        u: vec![[0.0; 3]; n + 1],
        dd: vec![0.0; n + 1],
        uu: vec![0.0; n + 1],
        a: vec![[0.0; 3]; n + 1],
    }
}

fn main() {
    println!("planar ABA, implicit joint spring/damper, f64, one thread: ns per piece per step");
    for &branched in &[false, true] {
        for &n in &[16usize, 64, 200, 1000, 10_000] {
            let t = Tree::new(n, branched);
            let mut q = vec![0.01; n];
            let mut qd = vec![0.0; n];
            let mut qdd = vec![0.0; n];
            let mut w = work(n);
            let steps = (2_000_000 / n).max(20);
            let t0 = Instant::now();
            for _ in 0..steps {
                t.accel(&q, &qd, 1.0 / 240.0, &mut qdd, &mut w);
                for i in 0..n {
                    qd[i] += qdd[i] / 240.0;
                    q[i] += qd[i] / 240.0;
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let per = dt / (steps * n) as f64 * 1e9;
            println!(
                "{:8} N {:6}: {:7.1} ns/piece/step; a whole step {:9.2} µs; q[0] {:+.3e} (so the loop is not removed)",
                if branched { "branched" } else { "chain" },
                n,
                per,
                per * n as f64 / 1e3,
                q[0]
            );
        }
    }
}
