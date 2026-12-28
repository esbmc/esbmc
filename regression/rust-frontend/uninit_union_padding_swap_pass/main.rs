#[repr(C)]
#[derive(Clone, Copy)]
struct Padded {
    a: u8,
    b: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union View {
    padded: Padded,
    bytes: [u8; 4],
}

fn main() {
    let mut v = View { bytes: [7; 4] };
    let mut w = View { bytes: [8; 4] };
    unsafe {
        std::mem::swap(&mut v.padded, &mut w.padded);
        v.bytes[1] = 1;
        assert!(v.bytes == [8, 1, 8, 8]);
        // `ptr::swap` copies the padding too.
        w.bytes = [9; 4];
        std::ptr::swap(&raw mut v.padded, &raw mut w.padded);
        assert!(v.bytes == [9; 4]);
        assert!(w.bytes == [8, 1, 8, 8]);
    }
}
