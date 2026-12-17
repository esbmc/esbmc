fn read(s: &[u16], i: usize) -> u16 {
    s[i]
}

fn main() {
    let a = [1u16, 2, 3];
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    assert!(read(&a, i) > 0);
}
