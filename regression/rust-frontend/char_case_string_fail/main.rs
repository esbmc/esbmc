// The uppercase of U+0250 takes three bytes, not two.
fn main() {
    let text = "ɐ";
    let upper: String = text.chars().flat_map(char::to_uppercase).collect();
    assert!(upper.len() == text.len());
}
