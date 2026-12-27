use std::fmt;

struct P;
impl fmt::Display for P {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", "pq", 'r')
    }
}
// The capacity of std in the pinned toolchain.
fn main() {
    assert!(format!("{P}").capacity() == 8);
    assert!(format!("a{P}").capacity() == 4);
    assert!(P.to_string().capacity() == 8);
}
