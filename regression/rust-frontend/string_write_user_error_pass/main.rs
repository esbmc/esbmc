use std::cell::Cell;
use std::fmt::{self, Write};

struct Even<'a>(u8, &'a Cell<u8>);
impl fmt::Display for Even<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.1.set(self.1.get() + 1);
        f.write_str("e")?;
        if self.0 % 2 == 0 {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}
fn main() {
    let calls = Cell::new(0);
    let n = esbmc::any_u8();
    let mut s = String::from("x");
    let result = write!(s, "a{}b{}", Even(n, &calls), Even(2, &calls));
    if n % 2 == 0 {
        assert!(result.is_ok() && s == "xaebe" && calls.get() == 2);
    } else {
        assert!(result.is_err() && s == "xae" && calls.get() == 1);
    }
}
