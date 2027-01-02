fn main() {
    let flag = esbmc::any_bool();
    esbmc::assume(!flag);
    assert!(format!("{flag:.4}").len() == 5);
}
