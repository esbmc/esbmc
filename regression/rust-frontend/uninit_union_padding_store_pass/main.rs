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
    unsafe {
        // Only the bytes of the fields are written.
        v.padded.a = 1;
        v.padded.b = 2;
        assert!(v.bytes == [1, 7, 2, 0]);
        let r = &mut v.padded;
        r.a = 3;
        assert!(v.bytes[1] == 7);
    }
}
