use std::fmt::{self, Write};

struct Long;
impl fmt::Display for Long {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("abcdefgh")
    }
}
fn main() {
    let mut s = String::from("start123");
    s.shrink_to_fit();
    let first = s.as_ptr();
    write!(s, "{Long}").unwrap();
    assert!(unsafe { *first } == b's');
}
