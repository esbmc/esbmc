fn main() {
    let x = esbmc::any_u8();
    let v = vec![(x, 2u8); 2];
    assert!(v.len() == 2 && v[0].0 == x && v[1].0 == x && v[1].1 == 2);
}
