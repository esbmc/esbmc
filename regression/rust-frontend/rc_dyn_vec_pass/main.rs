use std::cell::Cell;
use std::rc::{Rc, Weak};

trait Observer {
    fn notify(&self, event: u8);
}
struct Last(Cell<u8>);
struct Sum {
    seen: Cell<u8>,
    total: Cell<u32>,
}
impl Observer for Last {
    fn notify(&self, event: u8) {
        self.0.set(event);
    }
}
impl Observer for Sum {
    fn notify(&self, event: u8) {
        self.seen.set(self.seen.get() + 1);
        self.total.set(self.total.get() + event as u32);
    }
}

fn main() {
    let last = Rc::new(Last(Cell::new(0)));
    let sum = Rc::new(Sum { seen: Cell::new(0), total: Cell::new(0) });
    let owned: Vec<Rc<dyn Observer>> = vec![last.clone(), sum.clone()];
    let weak: Vec<Weak<dyn Observer>> = vec![Rc::downgrade(&owned[1])];
    let event = esbmc::any_u8();
    owned[0].notify(event);
    owned[1].notify(event);
    weak[0].upgrade().unwrap().notify(1);
    assert!(last.0.get() == event && sum.seen.get() == 2);
    assert!(sum.total.get() == event as u32 + 1);
}
