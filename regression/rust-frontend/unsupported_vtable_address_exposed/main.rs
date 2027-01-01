trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

fn main() {
    let x = 5u32;
    let r: &dyn T = &x;
    assert!(r.get() == 5);
    let address = &raw const r as usize + 8;
    let vtable = unsafe { *(address as *const usize) };
    assert!(vtable < 1000);
}
