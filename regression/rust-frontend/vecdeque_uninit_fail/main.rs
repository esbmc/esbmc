// Growing leaves an element that was never written uninitialised.
use std::collections::VecDeque;
use std::mem::MaybeUninit;
fn main() {
    let mut v: VecDeque<MaybeUninit<(u8, u32)>> = VecDeque::with_capacity(2);
    v.push_back(MaybeUninit::new((1, 2)));
    v.push_front(MaybeUninit::uninit());
    v.push_back(MaybeUninit::new((3, 4)));
    assert!(unsafe { v[1].assume_init() }.1 == 2);
    let bad = unsafe { v[0].assume_init() };
    assert!(bad.1 == bad.1);
}
