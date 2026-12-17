static TABLE: [(u8, u8); 3] = [(1, 2), (3, 4), (5, 6)];
static FLAG: bool = true;
static NEG: i32 = -7;
static LETTER: char = 'z';

fn entry(i: usize) -> (u8, u8) {
    TABLE[i]
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < TABLE.len());
    let (a, b) = entry(i);
    assert!(a == 2 * i as u8 + 1 && b == a + 1);
    assert!(FLAG && NEG == -7 && LETTER == 'z');
}
