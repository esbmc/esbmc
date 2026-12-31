use std::cell::Cell;

trait Super {}
trait Sub: Super {}
struct S<'a>(&'a Cell<u8>);
struct W<'a>(u32, &'a Cell<u8>);
impl Super for S<'_> {}
impl Super for W<'_> {}
impl Sub for S<'_> {}
impl Sub for W<'_> {}
impl Drop for S<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
impl Drop for W<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() + self.0 as u8);
    }
}

fn main() {
    let n = Cell::new(0);
    drop(Box::new(W(10, &n)) as Box<dyn Super>);
    assert!(n.get() == 10);
    let sub: Box<dyn Sub + Send> = Box::new(Sent(S(&n)));
    drop(sub as Box<dyn Super>);
    assert!(n.get() == 11);
    let sub: Box<dyn Sub> = Box::new(W(20, &n));
    drop(sub as Box<dyn Super>);
    assert!(n.get() == 31);
}

struct Sent<'a>(#[allow(dead_code)] S<'a>);
unsafe impl Send for Sent<'_> {}
impl Super for Sent<'_> {}
impl Sub for Sent<'_> {}
