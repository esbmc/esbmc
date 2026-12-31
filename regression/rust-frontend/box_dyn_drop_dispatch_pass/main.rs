// Dropping a `Box<dyn Trait>` runs the destructor of the concrete type its
// value has, once; a type without drop glue is only freed.
use std::cell::Cell;

trait T {
    fn id(&self) -> u8;
}

struct One<'a>(&'a Cell<u8>);
struct Two<'a>(&'a Cell<u8>);
struct Plain(u8);

impl T for One<'_> {
    fn id(&self) -> u8 {
        1
    }
}
impl T for Two<'_> {
    fn id(&self) -> u8 {
        2
    }
}
impl T for Plain {
    fn id(&self) -> u8 {
        self.0
    }
}
impl Drop for One<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
impl Drop for Two<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 10);
    }
}

fn main() {
    let count = Cell::new(0);
    let pick = esbmc::any_u8();
    let expected = {
        let b: Box<dyn T + '_> = if pick == 0 {
            Box::new(One(&count))
        } else if pick < 100 {
            Box::new(Two(&count))
        } else {
            Box::new(Plain(3))
        };
        assert!(count.get() == 0);
        b.id()
    };
    let dropped = match expected {
        1 => 1,
        2 => 10,
        _ => 0,
    };
    assert!(count.get() == dropped);
}
