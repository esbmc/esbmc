#[derive(Clone, Copy)]
#[repr(C)]
union Word {
    whole: u32,
    half: [u16; 2],
    bytes: [u8; 4],
    low: u8,
}

#[derive(Clone, Copy)]
union Signed {
    s: i32,
    u: u32,
}

struct Holder {
    tag: u8,
    word: Word,
}

fn lowest(w: Word) -> u8 {
    unsafe { w.low }
}

fn main() {
    let mut w = Word { whole: 0x0102_0304 };
    unsafe {
        assert!(w.bytes[0] == 4 && w.bytes[3] == 1);
        assert!(w.half[0] == 0x0304 && w.half[1] == 0x0102);
        assert!(w.low == 4);
        w.bytes[1] = 0xff;
        assert!(w.whole == 0x0102_ff04);
        w.half[1] = 0;
        assert!(w.whole == 0x0000_ff04);
        w.low = 7;
        assert!(w.whole == 0x0000_ff07);
    }
    let v = esbmc::any_u32();
    let x = Word { whole: v };
    let copy = x;
    unsafe {
        assert!(copy.whole == v);
        assert!(copy.low as u32 == v & 0xff);
        assert!(copy.half[1] as u32 == v >> 16);
        assert!(lowest(copy) == x.bytes[0]);
    }
    let n = esbmc::any_i32();
    let s = Signed { s: n };
    unsafe {
        assert!(s.u == n as u32);
        assert!((s.u as i32) == s.s);
    }
    let mut h = Holder { tag: 1, word: Word { bytes: [1, 2, 3, 4] } };
    h.tag = 2;
    unsafe {
        assert!(h.word.whole == 0x0403_0201);
    }
    let words = [Word { low: 9 }, Word { whole: 5 }];
    unsafe {
        assert!(words[1].whole == 5);
        assert!(words[0].low == 9);
    }
}
