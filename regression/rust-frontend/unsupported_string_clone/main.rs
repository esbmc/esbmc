fn main() {
    let s = String::from("a");
    let t = s.clone();
    assert!(t.len() == 1);
}
