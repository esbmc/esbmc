// The sorted positions form one cycle, so an index is followed through earlier swaps.
fn main() {
    let mut v = [30u8, 10, 20];
    v.sort_by_cached_key(|x| *x / 10);
    assert!(v[0] == 10 && v[1] == 20 && v[2] == 30);
}
