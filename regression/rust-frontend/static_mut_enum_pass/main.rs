use std::cell::Cell;
static mut LAST: Option<u8> = None;
struct Slot(Cell<Option<u8>>);
unsafe impl Sync for Slot {}
static SLOT: Slot = Slot(Cell::new(Some(4)));
fn main() {
    let x = esbmc::any_u8();
    assert!(SLOT.0.replace(None) == Some(4));
    assert!(SLOT.0.get().is_none());
    unsafe {
        assert!(LAST.is_none());
        LAST = Some(x);
        assert!(LAST == Some(x));
    }
}
