// The tail of the struct holds a vtable's address.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

struct Tail<X: ?Sized> {
    n: usize,
    x: X,
}

struct Held<'a>(&'a dyn T);

impl T for Held<'_> {
    fn get(&self) -> u32 {
        self.0.get()
    }
}

fn main() {
    let x = 5u32;
    let t: &Tail<dyn T> = &Tail { n: 1, x: Held(&x) };
    assert!(t.x.get() == 5 && t.n == 1);
    let words = t as *const Tail<dyn T> as *const usize;
    let vtable = unsafe { *words.add(2) };
    assert!(vtable < 1000);
}
