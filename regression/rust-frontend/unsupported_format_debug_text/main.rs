fn main() {
    let text = "a\n";
    assert!(format!("{text:?}").len() == 5);
}
