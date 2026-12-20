fn main() {
    let mut a = [1u8, 2, 3, 4];
    let [x, y] = unsafe { a.get_disjoint_unchecked_mut([0..2, 1..3]) };
    x[0] = 8;
    y[0] = 9;
}
