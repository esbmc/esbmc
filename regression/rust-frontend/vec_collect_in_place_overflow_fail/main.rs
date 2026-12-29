fn main() {
    let v = vec![esbmc::any_u8(), 1];
    let w: Vec<u8> = v.into_iter().map(|x| x + 1).collect();
    assert!(w.len() == 2);
}
