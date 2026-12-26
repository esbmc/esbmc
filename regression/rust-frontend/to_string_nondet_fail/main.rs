fn main() {
    let n = esbmc::any_u16();
    assert!(n.to_string().len() <= 4);
}
