fn main() {
    let b = String::from("ab").into_boxed_str();
    assert!(b.clone().len() == 2);
}
