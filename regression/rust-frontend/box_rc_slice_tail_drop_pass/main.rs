use std::cell::Cell;
use std::rc::Rc;

struct Log<'a>(&'a Cell<u32>, u32);
impl Drop for Log<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}
struct S<'a, T: ?Sized> {
    head: Log<'a>,
    count: u8,
    tail: T,
}

fn main() {
    let log = Cell::new(0);
    let s: Box<S<[Log]>> =
        Box::new(S { head: Log(&log, 3), count: 7, tail: [Log(&log, 1), Log(&log, 2)] });
    assert!(s.count == 7 && s.tail.len() == 2 && s.head.1 == 3);
    drop(s);
    assert!(log.get() == 312);
    let a: Rc<[Log]> = Rc::new([Log(&log, 4), Log(&log, 5)]);
    let b = a.clone();
    drop(a);
    assert!(log.get() == 312);
    drop(b);
    assert!(log.get() == 31245);
}
