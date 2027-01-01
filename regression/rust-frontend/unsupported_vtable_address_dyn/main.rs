// The value behind the `dyn Holder` holds a vtable's address.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

trait Holder {
    fn held(&self) -> u32;
}

struct Held<'a>(&'a dyn T);

impl Holder for Held<'_> {
    fn held(&self) -> u32 {
        self.0.get()
    }
}

fn main() {
    let x = 5u32;
    let h: &dyn Holder = &Held(&x);
    assert!(h.held() == 5);
    let words = h as *const dyn Holder as *const usize;
    let vtable = unsafe { *words.add(1) };
    assert!(vtable < 1000);
}
