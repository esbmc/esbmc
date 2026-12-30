use std::mem::MaybeUninit;

// With `repr(u8)` the enum has a tag, one byte that must be initialised.
#[repr(u8)]
#[derive(Clone, Copy)]
enum One {
    A,
}

fn main() {
    let mut ones = [MaybeUninit::<One>::uninit(); 2];
    ones[0].write(One::A);
    assert!(unsafe { ones.assume_init_ref() }.len() == 2);
}
