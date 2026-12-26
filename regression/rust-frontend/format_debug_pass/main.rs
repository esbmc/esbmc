fn main() {
    let (n, b, m) = (0i64, false, u64::MAX);
    assert!(format!("{n:?}{b:?}") == "0false");
    assert!(format!("{{}}{m}") == "{}18446744073709551615");
    assert!(format!("literal") == "literal");
    assert!(format!("") == "");
}
