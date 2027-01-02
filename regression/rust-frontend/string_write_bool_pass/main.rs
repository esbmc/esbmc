use std::fmt::Write;

fn main() {
    let b = esbmc::any_bool();
    let mut s = String::from("b");
    write!(s, "{b}").unwrap();
    assert!(s.len() == if b { 5 } else { 6 });
}
