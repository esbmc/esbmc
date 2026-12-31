fn main() {
    let b = esbmc::any_bool();
    assert!(b.to_string().len() == 4);
}
