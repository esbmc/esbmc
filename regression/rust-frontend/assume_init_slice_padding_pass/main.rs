use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let mut buf = [MaybeUninit::<Padded>::uninit(); 3];
    buf[0].write(Padded { a: 1, b: 2 });
    let p = buf[1].as_mut_ptr();
    unsafe {
        (&raw mut (*p).a).write(3);
        (&raw mut (*p).b).write(4);
        let s = buf[..2].assume_init_ref();
        assert!(s[0].b == 2 && s[1].b == 4);
    }
}
