use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::new([MaybeUninit::<u8>::uninit(); 2]);
    unsafe {
        (*a.as_mut_ptr())[1].write(3);
        assert!(*(*a.as_ptr())[1].as_ptr() == 3);
    }
}
