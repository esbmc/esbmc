use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut buf = [MaybeUninit::new(x), MaybeUninit::new(2), MaybeUninit::uninit()];
    let s = unsafe { buf[..2].assume_init_mut() };
    s[1] = x;
    s.swap(0, 1);
    s[0] ^= 1;
    assert!(unsafe { buf[0].assume_init() } == x ^ 1);
    assert!(unsafe { buf[1].assume_init() } == x);
}
