const T: [char; 3] = ['a', '\u{E9}', '\u{10FFFF}'];

struct P {
    c: char,
    n: u8,
}

fn up(c: &mut char) {
    if *c == 'a' {
        *c = 'A';
    }
}

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let mut p = P { c: T[i], n: 1 };
    up(&mut p.c);
    assert!(p.c != 'a');
    let o: Option<char> = if p.n == 1 { Some(p.c) } else { None };
    assert!(o.is_some());
    assert!(T[2] as u32 == 0x10FFFF);
}
