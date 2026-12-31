// esbmc-oracle: not inductive
fn sorted(a: &[u8; 4], k: usize) -> bool { a[k] <= a[k + 1] }
struct P { n: usize }
impl P { fn len(&self) -> usize { self.n } }
fn main() {
    let a = [1u8, 2, 3, 4];
    let p = P { n: 3 };
    let v = vec![1u8, 2, 3];
    let mut i = 0usize;
    esbmc::loop_invariant(|| i < p.len() && sorted(&a, 0) && i <= v.len() && v[0] == 1);
    while i < 3 { i += 1; }
    assert!(i == 3);
}
