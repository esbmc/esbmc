// The pointer to `n` is moved to the vtable's address, which needs no cast.
trait T {
    fn get(&self) -> u32;
}

impl T for u32 {
    fn get(&self) -> u32 {
        *self
    }
}

#[repr(C)]
struct Pair<'a> {
    r: &'a dyn T,
    n: usize,
}

fn main() {
    let x = 5u32;
    let pair = Pair { r: &x, n: 3 };
    assert!(pair.r.get() == 5);
    let whole = &raw const pair;
    let n = unsafe { &raw const (*whole).n };
    assert!(unsafe { *n } == 3);
    let vtable = unsafe { *n.sub(1) };
    assert!(vtable < 1000);
}
