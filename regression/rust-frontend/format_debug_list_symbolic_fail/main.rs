fn main() {
    let b = esbmc::any_bool();
    let s = format!("{:?}", [b]);
    assert!(s.len() == 6);
}
