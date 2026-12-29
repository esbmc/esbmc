fn main() {
    let mut v: Vec<String> = Vec::new();
    v.push(String::from("ab"));
    v.push(String::from("c"));
    assert!(v[0].len() == 2);
    assert!(v[1].as_bytes()[0] == b'c');
}
