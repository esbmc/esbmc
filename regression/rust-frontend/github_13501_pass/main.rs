use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<u32>::uninit();
    u.write(7);
    let v = u;
    assert!(unsafe { v.as_ptr().read() } == 7);
}
