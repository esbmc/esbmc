fn main() {
    let s = String::from("ab");
    let f: fn(&String) -> String = String::clone;
    let t = f(&s);
    assert!(t.as_ptr() == s.as_ptr());
}
