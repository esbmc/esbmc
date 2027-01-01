use std::rc::Rc;
fn main() {
    let shared = Rc::new(esbmc::any_u8());
    let kept = Rc::clone(&shared);
    let g = move || *shared;
    assert!(None.unwrap_or_else(g) == *kept);
    assert!(Rc::strong_count(&kept) == 2);
}
