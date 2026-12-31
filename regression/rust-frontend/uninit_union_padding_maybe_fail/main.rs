use std::mem::MaybeUninit;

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
    let p = (&raw mut v).cast::<MaybeUninit<Padded>>();
    unsafe {
        *p = MaybeUninit::new(Padded { a: 1, b: 2 });
        let x = v.bytes[1];
        let _x = x;
    }
}
