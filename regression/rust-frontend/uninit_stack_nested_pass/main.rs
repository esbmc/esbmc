use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::<[MaybeUninit<u8>; 2]>::uninit();
    unsafe {
        (*a.as_mut_ptr())[0].write(1);
        let b = *(*a.as_ptr())[0].as_ptr();
        assert!(b == 1);
    }
}
