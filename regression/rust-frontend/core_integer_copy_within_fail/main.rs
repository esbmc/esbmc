fn main() {
    let mut a = [1u8, 2, 3, 4];
    a.copy_within(0..3, 1);
    assert!(a == [1, 1, 1, 1]);
}
