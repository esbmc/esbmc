fn main() {
    let mut a = [1u8, 2, 3, 4];
    let [_x, _y] = unsafe { a.get_disjoint_unchecked_mut([0..1, 2..5]) };
}
