fn main() {
    let mut a = [1u8, 2, 3, 4];
    a.rotate_left(1);
    assert!(a[0] == 1);
}
