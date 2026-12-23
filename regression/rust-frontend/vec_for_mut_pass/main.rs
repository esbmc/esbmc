// `for x in &mut v` writes through to the vector.
fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 100);
    let mut v = vec![a, 1, 2];
    for x in &mut v {
        *x *= 2;
    }
    assert!(v[0] == 2 * a);
    assert!(v[1] == 2 && v[2] == 4);
}
