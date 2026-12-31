use std::mem::MaybeUninit;

#[repr(C)]
struct Padded(u8, u32);

fn main() {
    let x = esbmc::any_u8();
    let mut a = [MaybeUninit::<Padded>::uninit(), MaybeUninit::new(Padded(2, 3))];
    let bytes = a.as_mut_ptr() as *mut u8;
    for i in 0..8 {
        unsafe { bytes.add(i).write(x) };
    }
    a.rotate_left(1);
    let moved = unsafe { (a.as_ptr() as *const u8).add(8) };
    assert!(unsafe { moved.read() == x && moved.add(1).read() == x && moved.add(7).read() == x });
}
