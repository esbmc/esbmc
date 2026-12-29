use std::cell::Cell;
use std::fmt;

struct Digit<'a>(u8, &'a Cell<u8>);
impl fmt::Debug for Digit<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.1.set(self.1.get() * 10 + self.0);
        f.write_str("digit")
    }
}
struct Reset<'a>(&'a Cell<u8>);
impl fmt::Debug for Reset<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.set(0);
        f.write_str("reset")
    }
}
fn main() {
    let seen = Cell::new(9);
    let (_, one, two) = dbg!(Reset(&seen), Digit(1, &seen), Digit(2, &seen));
    assert!(one.0 == 1 && two.0 == 2);
    assert!(seen.get() == 21);
}
