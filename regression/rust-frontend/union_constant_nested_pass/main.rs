#[derive(Clone, Copy)]
union Word {
    whole: u32,
    bytes: [u8; 4],
}

struct Pair {
    words: [Word; 2],
    tag: u8,
}

const PAIRS: Option<Pair> = Some(Pair {
    words: [Word { whole: 258 }, Word { bytes: [3, 0, 0, 4] }],
    tag: 5,
});
static TABLE: [Word; 2] = [Word { whole: 1 }, Word { whole: 512 }];

fn main() {
    let i = esbmc::any_u8() as usize % 2;
    let Some(p) = PAIRS else { panic!() };
    unsafe {
        assert!(p.words[0].bytes[1] == 1 && p.words[1].whole == 0x0400_0003);
        assert!(TABLE[i].bytes[i] == i as u8 + 1);
    }
    assert!(p.tag == 5);
}
