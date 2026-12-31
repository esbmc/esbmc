use std::mem;

fn main() {
    let r: &u8 = unsafe { mem::zeroed() };
    assert!(*r == 0);
}
