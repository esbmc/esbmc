fn main() {
    let mut a = [1u8, 2, 3, 4];
    // An empty range at the end of another does not overlap it.
    let [x, y, z] = unsafe { a.get_disjoint_unchecked_mut([2..2, 0..2, 2..4]) };
    assert!(x.is_empty());
    x.fill(0);
    y[0] = 5;
    z[1] = 6;
    assert!(a == [5, 2, 3, 6]);
}
