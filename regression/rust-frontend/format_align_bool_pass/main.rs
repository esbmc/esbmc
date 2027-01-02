fn main() {
    let b = esbmc::any_bool();
    let s = format!("{b:>5}");
    assert!(s.len() == 5 && (s.as_bytes()[0] == b' ') == b);
}
