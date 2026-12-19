fn main() {
    let mut a = [1u8, 2, 3, 4];
    a.rotate_left(1);
    assert!(a == [2, 3, 4, 1]);
    a.rotate_right(1);
    assert!(a == [1, 2, 3, 4]);
    let mut w = [10u32, 20, 30, 40, 50];
    w.rotate_left(2);
    assert!(w == [30, 40, 50, 10, 20]);
    w.rotate_right(3);
    assert!(w == [50, 10, 20, 30, 40]);
}
