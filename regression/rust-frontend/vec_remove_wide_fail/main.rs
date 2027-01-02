fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    let c = esbmc::any_u32();
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i < 3);
    let mut v = vec![a, b, c];
    v.remove(i);
    assert!(v[1] == c);
}
