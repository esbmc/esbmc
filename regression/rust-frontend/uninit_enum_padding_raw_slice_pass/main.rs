#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

fn main() {
    let x = [Padded { a: 1, b: 2 }; 2];
    let p = x.as_ptr();
    let bytes = core::ptr::slice_from_raw_parts(p.cast::<u8>(), 8);
    let v = unsafe { (&*bytes)[2] };
    assert!(v == 2);
}
