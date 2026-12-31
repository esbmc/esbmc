use std::sync::OnceLock;

fn main() {
    let x = esbmc::any_bool();
    let cell = OnceLock::new();
    if x {
        assert!(cell.set('a').is_ok());
    }
    let moved = cell;
    let p = &raw const moved;
    let seen = unsafe { &*p };
    assert!(seen.get() == x.then_some(&'a'));
}
