#[derive(Clone, Copy)]
union Word {
    whole: u32,
    low: u8,
}

fn main() {
    let mut w = Word { whole: 0x0102_0304 };
    unsafe {
        w.low = 0xff;
        assert!(w.whole == 0x0102_03ff);
        assert!(w.whole == 0x0102_0304);
    }
}
