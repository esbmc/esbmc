use std::collections::VecDeque;
use std::mem::MaybeUninit;

// Growing moves the bytes of the first element, also padding that was initialised.
fn main() {
    let mut v: VecDeque<MaybeUninit<(u8, u32)>> = VecDeque::with_capacity(2);
    v.push_back(MaybeUninit::uninit());
    v.push_front(MaybeUninit::uninit());
    unsafe { v[0].as_mut_ptr().cast::<u8>().write_bytes(7, 8) };
    v.push_back(MaybeUninit::uninit());
    let p = v[0].as_ptr().cast::<u8>();
    for k in 0..8 {
        assert!(unsafe { *p.add(k) } == 7);
    }
}
