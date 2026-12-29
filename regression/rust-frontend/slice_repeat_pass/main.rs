fn main() {
    let x = esbmc::any_u16();
    let v = [(1u8, x), (2, 7)].repeat(3);
    assert!(v.len() == 6);
    assert!(v[0] == (1, x) && v[2] == (1, x) && v[4] == (1, x));
    assert!(v[1] == (2, 7) && v[3] == (2, 7) && v[5] == (2, 7));
    assert!([()].repeat(5).len() == 5);
}
