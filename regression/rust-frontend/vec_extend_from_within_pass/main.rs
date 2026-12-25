fn main() {
    let a: [u8; 3] = [esbmc::any_u8(), esbmc::any_u8(), 5];
    let mut v = vec![a[0], a[1], a[2]];
    v.extend_from_within(1..);
    assert!(v.len() == 5 && v[0] == a[0] && v[2] == a[2]);
    assert!(v[3] == a[1] && v[4] == a[2]);
}
