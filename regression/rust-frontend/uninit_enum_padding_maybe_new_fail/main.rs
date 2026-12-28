use std::mem::MaybeUninit;

fn main() {
    let x: Option<u16> = None;
    let m = MaybeUninit::new(x);
    let v = unsafe { *(m.as_ptr() as *const u8).add(2) };
    let _v = v;
}
