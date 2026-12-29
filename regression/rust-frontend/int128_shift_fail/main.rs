fn main() {
    let s = esbmc::any_u32();
    esbmc::assume(s <= 128);
    let v = 1u128 << s;
    assert!(v != 0);
}
