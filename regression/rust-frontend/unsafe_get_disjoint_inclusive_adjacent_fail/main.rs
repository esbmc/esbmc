fn main() {
    let mut a = [1u8, 2, 3, 4];
    // Inclusive ranges sharing an endpoint overlap (`0..2` and `2..4` would not).
    let [_x, _y] = unsafe { a.get_disjoint_unchecked_mut([0..=2, 2..=3]) };
}
