// core casts the integer to a pointer.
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
    let address = (&raw const r).expose_provenance() + 8;
    let word = std::ptr::with_exposed_provenance::<usize>(address);
    let vtable = unsafe { *word };
    assert!(vtable < 1000);
}
