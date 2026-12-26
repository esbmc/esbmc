fn main() {
    let n = 255u8;
    let s = format!("{:x}", n);
    assert!(s == "ff");
}
