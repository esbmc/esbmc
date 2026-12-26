use std::mem::MaybeUninit;

fn main() {
    let v: Vec<u32> = Vec::with_capacity(1);
    let mut slot = MaybeUninit::<u32>::uninit();
    unsafe {
        // The stack slot receives bytes that were never written (esbmc#13501).
        std::ptr::copy_nonoverlapping(v.as_ptr(), slot.as_mut_ptr(), 1);
        let x = slot.as_ptr().read();
        assert!(x == x);
    }
}
