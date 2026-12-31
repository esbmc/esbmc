use std::cell::Cell;
use std::sync::Arc;

trait Named {
    fn id(&self) -> u8;
}
struct Small<'a>(&'a Cell<u8>);
struct Large<'a> {
    log: &'a Cell<u8>,
    data: [u64; 2],
}
impl Named for Small<'_> {
    fn id(&self) -> u8 {
        1
    }
}
impl Named for Large<'_> {
    fn id(&self) -> u8 {
        self.data[1] as u8
    }
}
impl Drop for Small<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
impl Drop for Large<'_> {
    fn drop(&mut self) {
        self.log.set(self.log.get() + self.data[0] as u8);
    }
}

fn main() {
    let log = Cell::new(0);
    let large = esbmc::any_bool();
    let a: Arc<dyn Named + '_> = if large {
        Arc::new(Large { log: &log, data: [10, 2] })
    } else {
        Arc::new(Small(&log))
    };
    let b = a.clone();
    drop(a);
    assert!(log.get() == 0);
    assert!(b.id() == 1 + large as u8);
    drop(b);
    assert!(log.get() == if large { 10 } else { 1 });
}
