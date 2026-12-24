use std::cell::RefCell;
struct Loud(u8);
impl Drop for Loud {
    fn drop(&mut self) {
        assert!(self.0 == 0);
    }
}
thread_local! { static L: RefCell<Loud> = const { RefCell::new(Loud(1)) }; }
fn main() {
    L.with(|l| l.borrow_mut().0 = esbmc::any_u8());
}
