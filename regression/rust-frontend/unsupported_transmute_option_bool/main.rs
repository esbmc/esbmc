use std::mem::transmute;

fn main() {
    let x = unsafe { transmute::<u8, Option<bool>>(2) };
    assert!(x.is_none());
}
