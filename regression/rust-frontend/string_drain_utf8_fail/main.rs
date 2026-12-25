fn main() {
    let mut s = String::from("x\u{e9}y\u{20ac}z");
    s.drain(3..);
    assert!(s.len() == 2);
}
