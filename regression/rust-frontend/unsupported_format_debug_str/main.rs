fn main() {
    let t = "a\n";
    let s = format!("{t:?}");
    assert!(s.len() == 5);
}
