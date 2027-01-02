fn main() {
    let c = esbmc::any_char();
    assert!(format!("{c}").len() < 4);
}
