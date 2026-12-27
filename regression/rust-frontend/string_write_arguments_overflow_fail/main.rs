use std::fmt::Write;

fn next(n: &mut u8) -> u8 {
    *n += 1;
    *n
}
fn main() {
    let mut n = 254u8;
    let mut s = String::new();
    write!(s, "{1}{0}", next(&mut n), next(&mut n)).unwrap();
    assert!(s.as_bytes()[0] == b'9');
}
