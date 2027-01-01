use std::cell::Cell;

struct Guard<'a>(&'a Cell<u8>, Box<u8>);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + *self.1);
    }
}

fn main() {
    let count = Cell::new(0);
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    let make: fn(_, _) -> _ = Guard;
    {
        let guard = make(&count, Box::new(x));
        assert!(count.get() == 0);
        assert!(*guard.1 == x);
    }
    assert!(count.get() == x);
    let some: fn(Box<u8>) -> Option<Box<u8>> = Some;
    assert!(*some(Box::new(x)).unwrap() == x);
}
