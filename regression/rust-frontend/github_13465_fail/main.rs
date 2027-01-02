fn main() {
    let v = [1u8, esbmc::any_u8(), 2];
    assert!(v.iter().max_by_key(|x| **x).map(|x| *x) == Some(2));
}
