#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

const ONE: Word = Word { whole: 1 };

fn low(w: &Word) -> u8 {
    unsafe { w.bytes[0] }
}

fn main() {
    let x = esbmc::any_u8();
    let w = if x > 9 { &ONE } else { &Word { whole: 7 } };
    assert!(low(w) == if x > 9 { 1 } else { 7 });
}
