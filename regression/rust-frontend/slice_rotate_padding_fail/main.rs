use std::mem::MaybeUninit;

#[repr(C)]
struct Padded(u8, u32);

fn main() {
    let mut a = [MaybeUninit::new(Padded(1, 2)), MaybeUninit::new(Padded(2, 3))];
    a.rotate_left(1);
    let padding = unsafe { (a.as_ptr() as *const u8).add(9) };
    let _x = unsafe { padding.read() };
}
