fn main() {
    let a = [1u8, 2, 3];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let s = &a[i..];
    assert!(s.len() == 3 - i);
}
