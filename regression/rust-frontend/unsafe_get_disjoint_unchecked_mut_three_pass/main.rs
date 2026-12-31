fn main() {
    let mut a = [1u8, 2, 3, 4];
    let [x, y, z] = unsafe { a.get_disjoint_unchecked_mut([3, 0, 1]) };
    *x += 10;
    *y += 20;
    *z += 30;
    assert!(a == [21, 32, 3, 14]);
}
