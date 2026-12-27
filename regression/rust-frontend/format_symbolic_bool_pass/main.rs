fn main() {
    let b = esbmc::any_bool();
    let s = format!("{b}{b:?}");
    assert!(s.len() == if b { 8 } else { 10 });
    assert!(s.as_bytes()[0] == if b { b't' } else { b'f' });
}
