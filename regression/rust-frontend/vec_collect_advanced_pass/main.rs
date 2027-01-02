// `from_iter` moves the two remaining elements to the front of the buffer with
// an overlapping copy.
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut it = vec![a[0], a[1], a[2]].into_iter();
    it.next();
    let v: Vec<u8> = it.collect();
    assert!(v.len() == 2 && v[0] == a[1]);
    assert!(v[1] == a[2]);
}
