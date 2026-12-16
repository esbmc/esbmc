fn tail(s: &[u8], n: usize) -> &[u8] {
    &s[..n]
}

fn main() {
    let a = [1u8, 2, 3];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 4);
    assert!(tail(&a, n).len() == n);
}
