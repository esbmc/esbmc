// Dyn boxes held by a struct, an `Option` and an array: a box moved out of
// the struct is dropped by its new owner, the others by the struct's glue.
use std::cell::Cell;

trait T {}

struct Add<'a>(&'a Cell<u8>, u8);

impl T for Add<'_> {}
impl Drop for Add<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + self.1);
    }
}

struct Held<'a> {
    a: Box<dyn T + 'a>,
    _b: Option<Box<dyn T + 'a>>,
    _c: [Box<dyn T + 'a>; 2],
}

fn main() {
    let sum = Cell::new(0);
    let some = esbmc::any_bool();
    {
        let h = Held {
            a: Box::new(Add(&sum, 1)),
            _b: if some { Some(Box::new(Add(&sum, 2))) } else { None },
            _c: [Box::new(Add(&sum, 4)), Box::new(Add(&sum, 8))],
        };
        let a = h.a;
        assert!(sum.get() == 0);
        drop(a);
        assert!(sum.get() == 1);
    }
    assert!(sum.get() == if some { 15 } else { 13 });
}
