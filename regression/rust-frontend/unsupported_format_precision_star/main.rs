fn main() {
    assert!(format!("{:.*}", 2, "abc").len() == 2);
}
