#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

fn main() {
    let v = esbmc::any_u32();
    let w = Word { whole: v };
    unsafe {
        assert!(w.bytes[0] as u32 == v & 0xff);
        assert!(w.bytes[3] as u32 == v & 0xff);
    }
}
