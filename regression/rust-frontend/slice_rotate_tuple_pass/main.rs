fn main() {
    let x = esbmc::any_u8();
    let mut a = [(x, 1u32), (2, 2), (3, 3), (4, 4)];
    a.rotate_left(1);
    assert!(a == [(2, 2), (3, 3), (4, 4), (x, 1)]);
    a.rotate_right(2);
    assert!(a == [(4, 4), (x, 1), (2, 2), (3, 3)]);
    a.rotate_left(0);
    a.rotate_left(4);
    assert!(a[1] == (x, 1));
}
