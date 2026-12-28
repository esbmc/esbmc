fn main() {
    let s = format!("{:?}", [Some([1u8, 2]), None]);
    assert!(s == "[Some([1, 2]), None])");
}
