use std::sync::Weak;

fn main() {
    let w: Weak<u32> = Weak::new();
    let p = Weak::into_raw(w);
    let w = unsafe { Weak::from_raw(p) };
    assert!(w.strong_count() == 0 && w.weak_count() == 0);
}
