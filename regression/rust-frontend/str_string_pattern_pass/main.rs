// A `&String` as the pattern of `starts_with`, `ends_with`, `strip_prefix`.
fn main() {
    let mut p = String::from("a");
    if esbmc::any_bool() {
        p.push('b');
    }
    assert!("abc".starts_with(&p));
    assert!(!"abc".ends_with(&p));
    assert!("abc".strip_prefix(&p).unwrap().len() == 3 - p.len());
}
