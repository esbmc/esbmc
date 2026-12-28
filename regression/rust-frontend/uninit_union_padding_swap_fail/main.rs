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
        assert!(v.padded.a == 8);
        let x = v.bytes[1];
        let _x = x;
    }
}
