#[repr(C)]
#[derive(Clone, Copy)]
union Half {
    whole: u16,
    bytes: (u8, u8),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Halves {
    low: Half,
    high: Half,
}

#[repr(C)]
union Word {
    raw: u32,
    halves: Halves,
    first: Half,
}

fn main() {
    let v = esbmc::any_u32();
    let mut w = Word { raw: v };
    unsafe {
        w.halves.high.whole = 7;
        assert!(w.raw >> 16 == 7);
        assert!(w.raw & 0xffff == 7);
    }
}
