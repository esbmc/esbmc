use std::rc::Weak;

fn main() {
    let w: Weak<u32> = Weak::new();
    let p = Weak::into_raw(w);
    let w = unsafe { Weak::from_raw(p) };
    assert!(w.upgrade().is_none());
    assert!(w.strong_count() == 0 && w.weak_count() == 0);
}
