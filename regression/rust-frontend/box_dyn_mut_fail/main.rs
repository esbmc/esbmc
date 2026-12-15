// A call through `&mut dyn` writes the boxed object: a translation that
// copied it would keep the old value and pass.
trait Counter {
    fn inc(&mut self);
    fn get(&self) -> u32;
}

struct C {
    n: u32,
}

impl Counter for C {
    fn inc(&mut self) {
        self.n += 1;
    }
    fn get(&self) -> u32 {
        self.n
    }
}

fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n < 10);
    let mut b: Box<dyn Counter> = Box::new(C { n });
    b.inc();
    assert!(b.get() == n);
}
