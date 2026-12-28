fn main() {
    let t = (esbmc::any_u8(), esbmc::any_u8());
    assert!(Some(&t).cloned() == Some((t.1, t.0)));
}
