fn main() {
    let n = 1u8;
    let s = format!("{:>5}", n);
    assert!(s.len() == 5);
}
