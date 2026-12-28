use std::mem::MaybeUninit;

fn get(_a: MaybeUninit<u16>, b: MaybeUninit<u32>) -> u32 {
    unsafe { *b.as_ptr() }
}
fn main() {
    let x = get(MaybeUninit::new(1), MaybeUninit::uninit());
    assert!(x == x);
}
