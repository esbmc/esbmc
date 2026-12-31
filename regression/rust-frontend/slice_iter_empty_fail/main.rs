fn main() {
    let a = [1u16, 2, 3, 4];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let mut n = 0usize;
    for _ in a[i..].iter() {
        n += 1;
    }
    assert!(n == 4 - i);
    assert!(n > 0, "the tail is never empty");
}
