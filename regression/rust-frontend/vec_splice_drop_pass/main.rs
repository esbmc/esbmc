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
        let mut v = vec![D(&log, 1), D(&log, 2), D(&log, 3)];
        let mut splice = v.splice(..2, [D(&log, 4)]);
        let first = splice.next();
        assert!(log.get() == 0);
        drop(splice);
        assert!(log.get() == 2);
        drop(first);
        assert!(log.get() == 21);
        assert!(v.len() == 2 && v[0].1 == 4 && v[1].1 == 3);
    }
    assert!(log.get() == 2143);
}
