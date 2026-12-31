fn main() {
    let x = esbmc::any_u8();
    let mut a = [1u8, 2];
    let r = a.each_mut();
    *r[1] = x;
    assert!(a[0] == 1);
    // The write reached the array.
    assert!(a[1] == 2);
}
