fn main() {
    let mut s = String::new();
    for i in 9..11 {
        s = format!("{s}{i},");
    }
    assert!(s.len() != 5);
}
