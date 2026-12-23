trait Value {
    fn get(&self) -> u8;
    fn set(&mut self, to: u8);
}
struct Byte(u8);
struct Wide {
    pad: u16,
    value: u32,
}
impl Value for Byte {
    fn get(&self) -> u8 {
        self.0
    }
    fn set(&mut self, to: u8) {
        self.0 = to;
    }
}
impl Value for Wide {
    fn get(&self) -> u8 {
        self.value as u8
    }
    fn set(&mut self, to: u8) {
        self.pad = 1;
        self.value = to as u32;
    }
}
struct Inner<T: ?Sized> {
    writes: u8,
    value: T,
}
struct Outer<T: ?Sized> {
    id: u16,
    inner: Inner<T>,
}

fn store(o: &mut Outer<dyn Value>, to: u8) -> u8 {
    o.id += 1;
    o.inner.writes += 1;
    o.inner.value.set(to);
    o.inner.value.get()
}

fn main() {
    let to = esbmc::any_u8();
    let mut a = Outer { id: 7, inner: Inner { writes: 0, value: Byte(0) } };
    let mut b = Outer { id: 8, inner: Inner { writes: 0, value: Wide { pad: 0, value: 0 } } };
    assert!(store(&mut a, to) == to);
    assert!(store(&mut b, to) == to);
    assert!(a.id == 8 && b.id == 9 && a.inner.writes == 1 && b.inner.writes == 1);
    assert!(a.inner.value.0 == to && b.inner.value.pad == 1);
    assert!(b.inner.value.value == to as u32);
}
