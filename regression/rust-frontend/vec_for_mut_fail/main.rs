// The write to the last element is visible: it is 2 only if `k` is 0.
fn main() {
    let mut v = vec![0u8, 1, 2];
    let k = esbmc::any_u8();
    esbmc::assume(k < 3);
    for x in &mut v {
        *x += k;
    }
    assert!(v[2] == 2);
}
