#[repr(C)]
#[derive(Clone, Copy)]
struct Parts {
    low: u8,
    high: u8,
    rest: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
union Register {
    raw: u32,
    parts: Parts,
    pairs: [(u8, u8); 2],
}

fn bump(p: &mut Parts) {
    p.high = p.high.wrapping_add(1);
}

fn main() {
    let v = esbmc::any_u32();
    let mut r = Register { raw: v };
    unsafe {
        assert!(r.parts.low as u32 == v & 0xff);
        assert!(r.parts.rest == (v >> 16) as i16);
        let Parts { high, .. } = r.parts;
        bump(&mut r.parts);
        assert!(r.raw >> 8 & 0xff == high.wrapping_add(1) as u32);
        assert!(r.raw & 0xffff_00ff == v & 0xffff_00ff);
        let copy = r;
        r.parts = Parts { low: 1, high: 2, rest: -1 };
        assert!(r.raw == 0xffff_0201);
        assert!(copy.parts.rest == (v >> 16) as i16);
    }
}
