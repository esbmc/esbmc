fn main() {
    let empty: [u8; 0] = [];
    assert!(format!("{empty:?}") == "[]");
    assert!(format!("{:?}", [true]) == "[true]");
    let s = format!("{:?}", [1, -2, 3]);
    assert!(s == "[1, -2, 3, ]");
}
