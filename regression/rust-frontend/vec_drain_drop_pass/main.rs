use std::cell::Cell;

struct D<'a>(&'a Cell<u32>, u32);

impl Drop for D<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

fn main() {
    let log = Cell::new(0);
    {
        let mut v = vec![D(&log, 1), D(&log, 2), D(&log, 3), D(&log, 4)];
        let mut it = v.drain(1..3);
        let first = it.next();
        assert!(log.get() == 0);
        drop(it);
        assert!(log.get() == 3);
        drop(first);
        assert!(log.get() == 32);
        assert!(v.len() == 2 && v[1].1 == 4);
    }
    assert!(log.get() == 3214);
}
