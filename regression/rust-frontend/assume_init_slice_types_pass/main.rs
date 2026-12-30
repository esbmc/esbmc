use std::mem::MaybeUninit;

fn main() {
    let c = esbmc::any_char();
    let chars = [MaybeUninit::new(c), MaybeUninit::uninit()];
    assert!(unsafe { chars[..1].assume_init_ref() }[0] == c);
    let units = [MaybeUninit::<()>::uninit(); 2];
    assert!(unsafe { units.assume_init_ref() }.len() == 2);
    let options = [MaybeUninit::new(Some(1u32)), MaybeUninit::new(None)];
    let s = unsafe { options.assume_init_ref() };
    assert!(s[0] == Some(1) && s[1].is_none());
}
