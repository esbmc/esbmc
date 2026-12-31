fn main() {
    let b = esbmc::any_bool();
    assert!(format!("{b}").len() == 4);
}
