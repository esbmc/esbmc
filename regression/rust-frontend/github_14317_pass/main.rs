use std::cell::Cell;
fn main() {
    let a = Cell::new(0u8);
    let mut parts: [Option<&Cell<u8>>; 2] = [None; 2];
    parts[1] = Some(&a);
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    if let Some(c) = parts[i] {
        c.set(1);
    }
    assert!(a.get() as usize == i);
}
