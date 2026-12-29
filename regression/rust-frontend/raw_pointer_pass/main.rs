fn main() {
    let mut x = esbmc::any_u8();
    let p = &raw const x;
    let m = &raw mut x;
    let a = [x, 2];
    let s: &[u8] = &a;
    let q = &raw const *s;
    assert!(q.len() == 2);
    let _ = (p, m);
}
