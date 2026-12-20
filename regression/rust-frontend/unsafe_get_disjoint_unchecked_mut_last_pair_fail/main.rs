fn main() {
    let mut a = [1u8, 2, 3, 4];
    let [x, y, z] = unsafe { a.get_disjoint_unchecked_mut([0, 2, 2]) };
    *x = 1;
    *y = 2;
    *z = 3;
}
