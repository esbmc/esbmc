fn main() {
    let mut a = [1u16, 2, 3, 4];
    a.rotate_right(1);
    assert!(a[0] == 2);
}
