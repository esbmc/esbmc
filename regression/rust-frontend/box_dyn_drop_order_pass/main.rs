// The destructor runs before the drops of the fields, in declaration order,
// and a reassigned box drops its old value first.
use std::cell::Cell;

trait T {}

struct Log<'a>(&'a Cell<u32>, u8);
struct Pair<'a> {
    log: &'a Cell<u32>,
    _first: Log<'a>,
    _second: Box<dyn T + 'a>,
}

impl T for Log<'_> {}
impl T for Pair<'_> {}
impl Drop for Log<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1 as u32);
    }
}
impl Drop for Pair<'_> {
    fn drop(&mut self) {
        self.log.set(self.log.get() * 10 + 1);
    }
}

fn main() {
    let log = Cell::new(0);
    let d = esbmc::any_u8();
    esbmc::assume(d < 10);
    let mut b: Box<dyn T + '_> = Box::new(Pair {
        log: &log,
        _first: Log(&log, 2),
        _second: Box::new(Log(&log, d)),
    });
    assert!(log.get() == 0);
    b = Box::new(Log(&log, 4));
    assert!(log.get() == 120 + d as u32);
    drop(b);
    assert!(log.get() == 1204 + 10 * d as u32);
}
