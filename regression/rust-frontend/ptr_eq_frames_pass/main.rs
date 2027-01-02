// Locals of active calls, parameters and captures are live objects.
trait Id {
    fn id(&self) -> u8;
}

struct X(u8);

impl Id for X {
    fn id(&self) -> u8 {
        self.0
    }
}

fn nested(n: u8, outer: *const u8) -> bool {
    let x = n;
    if n == 0 {
        return &raw const x != outer;
    }
    &raw const x != outer && nested(n - 1, &raw const x)
}

fn main() {
    assert!(nested(2, std::ptr::null()));
    let x = 1u32;
    let p = &raw const x;
    let captured = move || &raw const x == p;
    assert!(!captured());
    let (a, b) = (X(1), X(1));
    let (r, s): (&dyn Id, &dyn Id) = (&a, &b);
    assert!(r.id() == s.id() && !std::ptr::addr_eq(r, s));
}
