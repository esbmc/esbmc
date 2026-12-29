fn main() {
    let name = "é→z";
    // Two characters of two and three bytes.
    assert!(format!("{name:.2}").len() == 2);
}
