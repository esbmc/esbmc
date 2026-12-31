// Only the tag is needed to tell the variant.
use std::mem::MaybeUninit;

enum E {
    A(u32, char),
    B(u8),
    C,
}

fn main() {
    let mut b = Box::new(MaybeUninit::<E>::uninit());
    let p = b.as_mut_ptr();
    unsafe { p.cast::<u32>().add(1).write(0x11_0001) };
    let c = matches!(unsafe { &*p }, E::C);
    assert!(c || !c);
    let _ = (E::A(1, 'x'), E::B(0));
}
