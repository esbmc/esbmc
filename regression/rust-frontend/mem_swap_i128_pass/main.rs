fn main() {
    let (mut s, mut t) = (esbmc::any_i128(), esbmc::any_i128());
    let (s0, t0) = (s, t);
    core::mem::swap(&mut s, &mut t);
    assert!(s == t0 && t == s0);
}
