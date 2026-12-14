#[derive(PartialEq)]
enum Mode {
    Off,
    On,
}

struct Table {
    keys: &'static [u8],
    size: usize,
}

const DIGITS: &[u8] = &[4, 5, 6];
const TABLE: Table = Table { keys: &[7, 8], size: 2 };
const PAIR: (&u8, u16) = (&9, 300);
const NESTED: &&i16 = &&-3;

fn get() -> &'static [u8; 2] {
    &[1, 2]
}

fn sum(s: &[u8]) -> u16 {
    let mut i = 0;
    let mut t = 0u16;
    while i < s.len() {
        t += s[i] as u16;
        i += 1;
    }
    t
}

fn main() {
    let s: &[u8] = &[1, 2, 3];
    assert!(s.len() == 3 && s[2] == 3 && sum(s) == 6);
    assert!(DIGITS.len() == 3 && sum(DIGITS) == 15);

    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(DIGITS[i] == 4 + i as u8);

    assert!(TABLE.keys.len() == TABLE.size && TABLE.keys[1] == 8);
    assert!(*PAIR.0 == 9 && PAIR.1 == 300);
    assert!(**NESTED == -3);

    let g = get();
    assert!(g[0] == 1 && g[1] == 2);

    let empty: &[u32] = &[];
    assert!(empty.len() == 0);

    let m = if esbmc::any_bool() { Mode::On } else { Mode::Off };
    assert!(m == Mode::Off || m == Mode::On);
    let r = &Some(5u8);
    assert!(matches!(r, Some(5)));
}
