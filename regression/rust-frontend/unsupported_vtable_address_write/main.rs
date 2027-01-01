// A null vtable is undefined behaviour, but 0 is the tag of `u32`.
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
    let words = [&raw const x as usize, 0];
    let forged = unsafe { *(words.as_ptr() as *const &dyn T) };
    assert!(forged.get() == 5);
}
