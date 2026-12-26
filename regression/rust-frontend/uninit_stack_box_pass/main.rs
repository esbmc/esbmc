use std::mem::MaybeUninit;

fn main() {
    let mut b = Box::new(MaybeUninit::<u32>::uninit());
    b.write(5);
    assert!(unsafe { *b.as_ptr() } == 5);
}
