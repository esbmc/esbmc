fn main() {
    let mut a = [1u8, 2, 3, 4];
    a.copy_within(0..3, 1);
    assert!(a == [1, 1, 2, 3]);
    let mut b = [1u8, 2, 3, 4];
    b.copy_within(1..4, 0);
    assert!(b == [2, 3, 4, 4]);
    let mut c = [esbmc::any_i32(), 5, 6];
    let first = c[0];
    c.copy_within(0..1, 2);
    assert!(c[2] == first && c[1] == 5);
}
