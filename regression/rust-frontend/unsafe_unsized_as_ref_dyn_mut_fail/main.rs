trait Counter {
    fn bump(&mut self) -> u32;
}

struct C(u32);

impl Counter for C {
    fn bump(&mut self) -> u32 {
        self.0 += 1;
        self.0
    }
}

fn main() {
    let mut c = C(esbmc::any_u8() as u32);
    let start = c.0;
    let p: *mut dyn Counter = &mut c as *mut C;
    let first = unsafe { p.as_mut().unwrap().bump() };
    assert!(first == start + 1);
    // The write went through: a second bump continues from it.
    assert!(unsafe { p.as_mut().unwrap().bump() } == start + 1);
}
