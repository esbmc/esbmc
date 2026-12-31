fn main() {
    let x = esbmc::any_f64();
    assert!(x.to_string().len() > 0);
}
