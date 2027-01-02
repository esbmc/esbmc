#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

static mut STATE: Word = Word { bytes: [1, 2, 0, 0] };

fn main() {
    let x = esbmc::any_u8();
    unsafe {
        STATE.bytes[3] = x;
        assert!(STATE.whole == 513);
    }
}
