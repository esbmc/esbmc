fn main() {
    let mut a = [esbmc::any_i8(), 0, 0];
    for v in &mut a {
        *v = v.wrapping_add(1);
    }
    assert!(a[1] == 1 && a[2] == 1);
    assert!(a[0] != i8::MIN, "the first element is written");
}
