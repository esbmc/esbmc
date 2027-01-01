use std::cell::Cell;
use std::fmt;

struct Small<'a>(u8, &'a Cell<bool>);
impl fmt::Display for Small<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.1.set(true);
        if self.0 < 100 {
            f.write_str("small")
        } else {
            Err(fmt::Error)
        }
    }
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 101);
    let printed = Cell::new(false);
    println!("{}", Small(n, &printed));
    assert!(printed.get());
}
