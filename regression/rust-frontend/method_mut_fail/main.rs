struct Counter {
    n: u16,
}

impl Counter {
    fn add(&mut self, k: u16) {
        self.n += k;
    }
}

fn main() {
    let k = esbmc::any_u16();
    esbmc::assume(k < 10);
    let mut c = Counter { n: 0 };
    c.add(k);
    assert!(c.n == 0);
}
