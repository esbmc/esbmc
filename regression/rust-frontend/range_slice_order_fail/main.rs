fn main() {
    let a = [1u8, 2, 3];
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= 3 && j <= 3);
    let s = &a[i..j];
    assert!(s.len() <= 3);
}
