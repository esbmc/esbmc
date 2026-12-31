fn main() {
    let a: [u8; 3] = [esbmc::any_u8(), esbmc::any_u8(), 5];
    let mut v = vec![a[0], a[1], a[2]];
    v.extend_from_within(1..);
    assert!(v[3] == a[0]);
}
