fn main() {
    let a = esbmc::any_i32();
    let lo = esbmc::any_i32();
    let hi = esbmc::any_i32();
    esbmc::assume(lo <= hi);
    let c = a.clamp(lo, hi);
    assert!(lo <= c && c <= hi);
    assert!(c == a || c == lo || c == hi);
    assert!(a < lo || a > hi || c == a);
}
