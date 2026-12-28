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
        assert!(w.halves.high.whole == (v >> 16) as u16);
        assert!(w.first.whole == v as u16);
        w.halves.low.whole = 0x1234;
        assert!(w.raw == v & 0xffff_0000 | 0x1234);
        let low = w.halves.low;
        assert!(low.whole == 0x1234);
    }
}
