fn main() {
    let upper: String = "aß".chars().flat_map(char::to_uppercase).collect();
    assert!(upper == "ASS");
    assert!('é'.to_uppercase().to_string() == "É");
    assert!(format!("{}!", 'ﬁ'.to_uppercase()) == "FI!");
    let mut lower = String::from("x");
    lower.extend('Ω'.to_lowercase());
    assert!(lower == "xω");
}
