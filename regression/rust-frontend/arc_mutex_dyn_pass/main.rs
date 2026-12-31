use std::sync::{Arc, Mutex};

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
    let up: Arc<Mutex<dyn Counter>> = Arc::new(Mutex::new(Up(0)));
    let double: Arc<Mutex<dyn Counter>> = Arc::new(Mutex::new(Double { calls: 0, sum: 0 }));
    let d = double.clone();
    up.lock().unwrap().step(by);
    d.lock().unwrap().step(by);
    assert!(up.lock().unwrap().total() == by as u32);
    let total = double.lock().unwrap().total();
    assert!(total == 2 * by as u32);
}
