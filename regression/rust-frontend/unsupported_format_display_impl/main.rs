use std::fmt;

struct Loud(u8);

impl fmt::Display for Loud {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 != 3);
        f.write_str("loud")
    }
}

fn main() {
    let s = format!("{}", Loud(3));
    assert!(s.len() == 4);
}
