trait Value {
    fn get(&self) -> u128;
}
impl Value for u8 {
    fn get(&self) -> u128 {
        *self as u128
    }
}
impl Value for u32 {
    fn get(&self) -> u128 {
        *self as u128
    }
}
impl Value for u128 {
    fn get(&self) -> u128 {
        *self
    }
}
struct Inner<T: ?Sized> {
    n: u16,
    value: T,
}
struct Outer<T: ?Sized> {
    id: u8,
    inner: Inner<T>,
}

fn main() {
    let x = esbmc::any_u8();
    let a = Outer { id: 1, inner: Inner { n: 10, value: x } };
    let b = Outer { id: 2, inner: Inner { n: 20, value: 70000 + x as u32 } };
    let c = Outer { id: 3, inner: Inner { n: 30, value: (1 << 100) + x as u128 } };
    let pick = (esbmc::any_bool(), esbmc::any_bool());
    let o: &Outer<dyn Value> = match pick {
        (false, false) => &a,
        (true, false) => &b,
        _ => &c,
    };
    assert!(o.inner.n == 10 * o.id as u16);
    let base: u128 = match pick {
        (false, false) => 0,
        (true, false) => 70000,
        _ => 1 << 100,
    };
    assert!(o.inner.value.get() == base + x as u128);
}
