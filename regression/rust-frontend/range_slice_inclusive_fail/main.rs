fn main() {
    let a = [1u8, 2, 3];
    let j = esbmc::any_usize();
    esbmc::assume(j <= 3);
    let s = &a[..=j];
    assert!(s.len() == j + 1);
}
