fn main() {
    let a = [1u8, 2, 3, 4];
    assert!(format!("{:?}", &a[..0]) == "[]");
    assert!(format!("{:?}", &a[3..]) == "[4]");
    let s = format!("{:?}", &a[1..3]);
    assert!(s == "[2, 3]");
}
