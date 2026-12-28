fn main() {
    assert!("a::b".rfind("::") == Some(1));
    assert!("xa::b".contains("::"));
}
