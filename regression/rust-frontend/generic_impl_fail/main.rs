struct Wrap<T> {
    inner: T,
}

impl<T: Copy> Wrap<T> {
    fn set(&mut self, v: T) {
        self.inner = v;
    }
}

fn main() {
    let x = esbmc::any_u16();
    let mut w = Wrap { inner: 0u16 };
    w.set(x);
    assert!(w.inner != 300);
}
