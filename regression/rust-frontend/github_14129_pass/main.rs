use std::mem::MaybeUninit;

fn main() {
    let mut buf = [MaybeUninit::<u8>::uninit(); 4];
    buf[0] = MaybeUninit::new(esbmc::any_u8());
    buf[1] = MaybeUninit::new(7);
    let s = unsafe { buf[..2].assume_init_ref() };
    assert!(s.len() == 2 && s[1] == 7);
}
