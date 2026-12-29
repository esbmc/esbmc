fn main() {
    let mut v = vec![1u8, 2];
    let i = esbmc::any_u8() as usize;
    esbmc::assume(i > 2);
    v.insert(i, 0);
}
