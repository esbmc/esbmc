#[repr(C)]
struct Padded {
    a: u8,
    b: u32,
}

fn main() {
    let mut b = Box::<Padded>::new_uninit();
    let p = b.as_mut_ptr();
    unsafe {
        (&raw mut (*p).a).write(3);
        (&raw mut (*p).b).write(4);
    }
    let b = unsafe { b.assume_init() };
    assert!(b.a == 3 && b.b == 4);
}
