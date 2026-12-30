use std::mem::MaybeUninit;

// Rust gives an enum with one unit variant no tag, so nothing here is uninitialised.
#[derive(Clone, Copy)]
enum One {
    A,
}

fn main() {
    let mut ones = [MaybeUninit::<One>::uninit(); 2];
    assert!(unsafe { ones.assume_init_ref() }.len() == 2);
    assert!(unsafe { ones[1..].assume_init_mut() }.len() == 1);
    assert!(matches!(unsafe { ones[0].assume_init() }, One::A));
}
