fn main() {
    let mut a = [1u8, 2, 3, 4];
    // An empty range inside another counts as overlapping it.
    let [_x, _y] = unsafe { a.get_disjoint_unchecked_mut([1..1, 0..3]) };
}
