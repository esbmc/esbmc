use std::cell::Cell;

#[derive(Debug)]
struct Guard<'a>(&'a Cell<u8>);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}
fn main() {
    let drops = Cell::new(0);
    let guard = dbg!(Box::new(Guard(&drops)));
    assert!(drops.get() == 0);
    drop(guard);
    assert!(drops.get() == 2);
}
