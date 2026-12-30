use std::mem::MaybeUninit;

fn main() {
    let mut buf = [MaybeUninit::<u32>::uninit(); 2];
    assert!(unsafe { buf[1..1].assume_init_ref() }.is_empty());
    assert!(unsafe { buf[2..].assume_init_mut() }.is_empty());
}
