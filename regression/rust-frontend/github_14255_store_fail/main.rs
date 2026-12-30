use std::mem::MaybeUninit;

fn main() {
    let a = [1u8; 4];
    let mut m = MaybeUninit::new([1u8; 4]);
    let u: MaybeUninit<[u8; 4]> = MaybeUninit::uninit();
    let from = a.as_ptr() as usize;
    if m.as_mut_ptr() as usize ^ from == 64 {
        // The address of m.
        let to = (from ^ 64) as *mut MaybeUninit<[u8; 4]>;
        unsafe { to.write(u) };
        let _ = unsafe { m.assume_init_ref()[0] };
    }
}
