struct Wrap<T> {
    inner: T,
}

impl<T: Copy> Wrap<T> {
    fn get(&self) -> T {
        self.inner
    }
}

fn main() {
    let w = Wrap { inner: 7u8 };
    assert!(w.get() == 7);
}
