use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::<[MaybeUninit<u8>; 2]>::uninit();
    unsafe {
        (*a.as_mut_ptr())[0].write(1);
        let x = *(*a.as_ptr())[1].as_ptr();
        assert!(x == x);
    }
}
