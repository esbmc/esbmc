use std::mem::MaybeUninit;

fn main() {
    let a = [1u8; 4];
    let m: MaybeUninit<[u8; 4]> = MaybeUninit::uninit();
    let from = a.as_ptr() as usize;
    if m.as_ptr() as usize ^ from == 64 {
        // The address of m.
        let _ = unsafe { ((from ^ 64) as *const u8).read() };
    }
}
