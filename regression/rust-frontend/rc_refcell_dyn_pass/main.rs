use std::cell::RefCell;
use std::rc::Rc;

trait Counter {
    fn step(&mut self, by: u8);
    fn total(&self) -> u32;
}
struct Up(u8);
struct Double {
    calls: u8,
    sum: u32,
}
impl Counter for Up {
    fn step(&mut self, by: u8) {
        self.0 = self.0.wrapping_add(by);
    }
    fn total(&self) -> u32 {
        self.0 as u32
    }
}
impl Counter for Double {
    fn step(&mut self, by: u8) {
        self.calls += 1;
        self.sum += 2 * by as u32;
    }
    fn total(&self) -> u32 {
        self.sum
    }
}

fn main() {
    let by = esbmc::any_u8();
    let c: Rc<RefCell<dyn Counter>> = if esbmc::any_bool() {
        Rc::new(RefCell::new(Up(0)))
    } else {
        Rc::new(RefCell::new(Double { calls: 0, sum: 0 }))
    };
    let d = c.clone();
    d.borrow_mut().step(by);
    let total = c.borrow().total();
    assert!(total == by as u32 || total == 2 * by as u32);
}
