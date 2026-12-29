fn main() {
    let s = String::from("ab");
    let f: fn(&String) -> String = String::clone;
    let t = f(&s);
    let u = Some(&s).map(String::clone).unwrap();
    let v = Some(&s).cloned().unwrap();
    assert!(t == "ab" && u == "ab" && v == "ab");
    assert!(t.as_ptr() != s.as_ptr() && u.as_ptr() != t.as_ptr());
}
