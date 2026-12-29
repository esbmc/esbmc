use std::cell::Cell;
use std::fmt;

struct Count<'a>(&'a Cell<u8>, u8);
impl fmt::Display for Count<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.set(self.0.get() * 3 + self.1);
        f.write_str("count")
    }
}
fn main() {
    let calls = Cell::new(0);
    let (one, two) = (Count(&calls, 1), Count(&calls, 2));
    print!("{} {:.1} {}", one, 1.5, two);
    assert!(calls.get() == 5);
    calls.set(0);
    eprint!("{1} {0} {1}", one, two);
    println!("{}", calls.get());
    assert!(calls.get() == 23);
}
