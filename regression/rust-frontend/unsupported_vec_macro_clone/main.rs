fn main() {
    let b = String::from("ab").into_boxed_str();
    let v = vec![b; 2];
    assert!(v[1].len() == 2);
}
