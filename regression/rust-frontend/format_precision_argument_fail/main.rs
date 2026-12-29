fn main() {
    let (width, most) = (2, 3);
    let s = format!("{:width$.most$}", "abcd");
    assert!(s.len() == width);
}
