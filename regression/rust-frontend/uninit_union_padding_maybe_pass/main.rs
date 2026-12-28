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
        assert!(v.bytes[2] == 2);
        *p = MaybeUninit::uninit();
        v.bytes = [3; 4];
        let q = (&raw const v).cast::<MaybeUninit<Padded>>();
        assert!((*q).assume_init().b == 0x0303);
    }
}
