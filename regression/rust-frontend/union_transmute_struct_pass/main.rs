use std::mem::transmute;

#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

#[repr(C)]
struct Tagged {
    words: [Word; 2],
    tag: u32,
}

fn main() {
    let (x, tag) = (esbmc::any_u8(), esbmc::any_u8());
    let t = Tagged {
        words: [Word { whole: 5 }, Word { bytes: [1, x, 0, 0] }],
        tag: tag as u32,
    };
    let w: [u32; 3] = unsafe { transmute(t) };
    assert!(w == [5, 1 + 256 * x as u32, tag as u32]);
    let t: Tagged = unsafe { transmute(w) };
    assert!(unsafe { t.words[1].bytes[1] } == x && t.tag == tag as u32);
}
