use std::mem::MaybeUninit;

fn main() {
    let x: Option<u16> = Some(5);
    let m = MaybeUninit::new(x);
    let v = unsafe { *(m.as_ptr() as *const u8).add(2) };
    assert!(v == 5);
}
