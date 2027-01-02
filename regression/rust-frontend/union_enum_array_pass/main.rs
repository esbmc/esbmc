#[derive(Clone, Copy, PartialEq)]
enum Color {
    Red,
    Green,
    Blue,
}

union Bits {
    colors: [Color; 2],
    word: u16,
}

fn main() {
    let word = esbmc::any_u16();
    esbmc::assume(word & 0xFF < 3 && word >> 8 < 3);
    let b = Bits { word };
    let colors = unsafe { b.colors };
    assert!(colors[0] as u16 == word & 0xFF);
    assert!((colors[1] == Color::Blue) == (word >= 0x200));
}
