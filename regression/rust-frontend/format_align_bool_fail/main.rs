fn main() {
    let b = esbmc::any_bool();
    let s = format!("{b:4}");
    // `false` is longer than the width.
    assert!(s.len() == 4);
}
