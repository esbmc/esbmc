#[derive(Clone, Copy)]
struct Wrap<T> {
    inner: T,
}

impl<T: Copy> Wrap<T> {
    fn new(inner: T) -> Wrap<T> {
        Wrap { inner }
    }
    fn get(&self) -> T {
        self.inner
    }
    fn set(&mut self, v: T) {
        self.inner = v;
    }
    fn pair<U: Copy>(&self, other: Wrap<U>) -> (T, U) {
        (self.inner, other.inner)
    }
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_i64();
    let mut a = Wrap::new(x);
    let b = Wrap::new(y);
    assert!(a.get() == x && b.get() == y);
    a.set(7);
    assert!(a.get() == 7);
    let (l, r) = a.pair(b);
    assert!(l == 7 && r == y);
    let (l, r) = b.pair(Wrap::new(true));
    assert!(l == y && r);
}
