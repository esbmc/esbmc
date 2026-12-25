fn main() {
    let x = esbmc::any_u8();
    let mut a = [x, 0];
    for r in a.each_mut() {
        *r += 1;
    }
    assert!(a[1] == 1);
}
