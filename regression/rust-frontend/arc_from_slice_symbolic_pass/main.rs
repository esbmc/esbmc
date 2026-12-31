use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let s = [1, x];
    let r: Arc<[u8]> = Arc::from(&s[..n]);
    assert!(r.len() == n);
    assert!(n < 2 || r[1] == x);
}
