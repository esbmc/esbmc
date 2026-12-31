// Each cast alone involves no type with a vtable's address.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

fn erase<X>(x: &X) -> *const () {
    x as *const X as *const ()
}

fn main() {
    let x = 5u32;
    let r: &dyn T = &x;
    assert!(r.get() == 5);
    let words = erase(&r) as *const usize;
    let vtable = unsafe { *words.add(1) };
    assert!(vtable < 1000);
}
