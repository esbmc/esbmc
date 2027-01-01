// esbmc#14493: the word holds the address of a vtable, which is not below 1000.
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
    let words = &raw const r as *const usize;
    let vtable = unsafe { *words.add(1) };
    assert!(vtable < 1000);
}
