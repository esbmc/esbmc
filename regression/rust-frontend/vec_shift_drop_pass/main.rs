use std::cell::Cell;
struct D<'a>(&'a Cell<u8>, u8);
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + self.1);
    }
}
fn main() {
    let n = Cell::new(0);
    let mut v = vec![D(&n, 1), D(&n, 10), D(&n, 100)];
    drop(v.remove(0));
    assert!(n.get() == 1);
    v.insert(2, D(&n, 20));
    assert!(n.get() == 1);
    drop(v);
    assert!(n.get() == 131);
}
