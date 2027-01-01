fn main() {
    let mut v = vec![String::from("a"), String::from("bc"), String::from("def")];
    v.rotate_right(1);
    assert!(v[0] == "def" && v[1] == "a" && v[2] == "bc");
}
