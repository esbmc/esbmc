use std::mem;

fn main() {
    let z: u8 = unsafe { mem::zeroed() };
    let w = z - 1;
    assert!(w == 255);
}
