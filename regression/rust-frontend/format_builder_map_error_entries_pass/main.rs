use std::cell::Cell;
use std::fmt;
use std::fmt::Write;

struct D<'a>(u8, &'a Cell<u32>);
impl D<'_> {
    fn log(&self, n: u8) {
        self.1.set(self.1.get() * 10 + u32::from(n));
    }
}
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.log(self.0);
    }
}
impl fmt::Debug for D<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.log(self.0 + 4);
        if self.0 == 2 {
            return Err(fmt::Error);
        }
        f.write_str("d")
    }
}
struct M<'a>(&'a Cell<u32>);
impl fmt::Debug for M<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = |n| D(n, self.0);
        f.debug_map().entries([(d(1), d(2)), (d(3), d(4))]).finish()
    }
}
fn main() {
    let calls = Cell::new(0);
    let mut s = String::new();
    assert!(write!(s, "{:?}", M(&calls)).is_err());
    assert!(s == "{d: ");
    assert!(calls.get() == 562143);
}
