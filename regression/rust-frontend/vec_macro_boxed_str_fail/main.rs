fn main() {
    let b = String::from("ab").into_boxed_str();
    let v = vec![b; 2];
    assert!(v.len() == 2 && v[1].as_bytes()[0] == b'b');
}
