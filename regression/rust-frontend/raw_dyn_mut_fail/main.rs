trait Counter {
    fn bump(&mut self, by: u8);
}

struct C {
    n: u8,
}

impl Counter for C {
    fn bump(&mut self, by: u8) {
        self.n = self.n.wrapping_add(by);
    }
}

fn main() {
    let by = esbmc::any_u8();
    let mut c = C { n: 0 };
    let p = &mut c as *mut C as *mut dyn Counter;
    unsafe { (*p).bump(by) };
    // Holds if the call wrote a copy of c.
    assert!(c.n == 0);
}
