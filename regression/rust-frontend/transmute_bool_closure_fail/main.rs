use std::mem::transmute;

fn main() {
    let x = esbmc::any_u8();
    // The closure itself has no `unsafe` block.
    let y = unsafe { (|| transmute::<u8, bool>(x))() };
    assert!(y || !y);
}
