fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 6);
    let mut count = 0u8;
    for _ in (0..n).step_by(2) {
        count += 1;
    }
    assert!(count <= 2);
}
