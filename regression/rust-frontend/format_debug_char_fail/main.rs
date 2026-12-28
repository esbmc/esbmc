// `'` is escaped here, and `"` is not.
fn main() {
    let (a, b, c) = ('"', '\'', '\\');
    assert!(format!("{a:?} {b:?} {c:?}") == "'\\\"' '\\'' '\\\\'");
    assert!(format!("{:?}{:?}{:?}", 'z', '\n', &'\u{1}') == "'z''\\n''\\u{1}'");
}
