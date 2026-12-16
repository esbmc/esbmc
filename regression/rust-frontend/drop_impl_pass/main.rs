// Destructors run once per value: at the end of its scope, when a binding is
// overwritten, and through generic code and `mem::drop`; a moved-out value is
// dropped by its new owner only.
struct Counter<'a> {
    hits: &'a mut u32,
    add: u32,
}

impl Drop for Counter<'_> {
    fn drop(&mut self) {
        *self.hits += self.add;
    }
}

fn consume<T>(_x: T) {}

fn main() {
    let mut a = 0u32;
    let mut b = 0u32;
    let mut c = 0u32;
    let add = esbmc::any_u8() as u32;
    {
        let _x = Counter { hits: &mut a, add };
    }
    assert!(a == add);
    let first = Counter { hits: &mut b, add: 1 };
    let second = Box::new(first);
    consume(second);
    assert!(b == 1);
    let maybe = if add > 100 { Some(Counter { hits: &mut c, add: 2 }) } else { None };
    drop(maybe);
    assert!(c == if add > 100 { 2 } else { 0 });
}
