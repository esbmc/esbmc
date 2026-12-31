fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [x, y];
    let r = a.each_ref();
    assert!(*r[0] == x);
    // The second reference is to y.
    assert!(*r[1] == x);
}
