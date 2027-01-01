// A move of a `MaybeUninit<T>`, here into the deque, does not keep the padding of `T`.
use std::collections::VecDeque;
use std::mem::MaybeUninit;
fn main() {
    let mut e = MaybeUninit::<(u8, u32)>::uninit();
    unsafe { e.as_mut_ptr().cast::<u8>().write_bytes(7, 8) };
    let mut v = VecDeque::with_capacity(2);
    v.push_back(e);
    v.push_front(e);
    v.push_back(e);
    for i in 0..3 {
        let p = v[i].as_ptr().cast::<u8>();
        for k in 0..8 {
            assert!(unsafe { *p.add(k) } == 7);
        }
    }
}
