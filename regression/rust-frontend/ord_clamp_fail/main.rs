fn main() {
    let a = esbmc::any_u8();
    let lo = esbmc::any_u8();
    let hi = esbmc::any_u8();
    let _ = a.clamp(lo, hi);
}
