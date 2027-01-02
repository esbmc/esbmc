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
    let (a, b) = (esbmc::any_u8(), esbmc::any_u16());
    let mut v = View { padded: Padded { a, b } };
    unsafe {
        assert!(v.bytes[0] == a);
        assert!(v.bytes[2] == b as u8);
        assert!(v.bytes[3] == (b >> 8) as u8);
        v.bytes[1] = 9;
        assert!(v.bytes == [a, 9, b as u8, (b >> 8) as u8]);
    }
}
