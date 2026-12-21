use std::sync::Weak;

fn main() {
    let x = esbmc::any_u32();
    let p: *const u32 = &x;
    let w = unsafe { Weak::from_raw(p) };
    assert!(w.strong_count() == 0);
}
