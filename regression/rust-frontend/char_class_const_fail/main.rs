fn main() {
    // A Chinese digit is a letter in Unicode, and not numeric.
    assert!('三'.is_alphabetic());
    assert!('三'.is_numeric());
}
