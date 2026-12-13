fn main() {
    let val = esbmc::any_i32();
    let dist = esbmc::any_u8();
    esbmc::assume(dist < 32);
    assert!(val >> dist >= 0);
}
