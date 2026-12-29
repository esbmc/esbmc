fn main() {
    let mut a = [0u8; 4];
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    a[i] = 1;
    assert!(a[3] == 0);
}
