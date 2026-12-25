struct Mixed<'a> {
    a: bool,
    b: f64,
    c: &'a u32,
    d: Option<char>,
    e: [u16; 3],
}

fn main() {
    let x = 7u32;
    let mixed = Mixed {
        a: true,
        b: 1.5,
        c: &x,
        d: Some('d'),
        e: [1, 2, 3],
    };
    let pair = ((), 9u16);
    let slots = (&mixed, &pair, "abc");
    let p = &raw const slots;
    let (m, q, s) = unsafe { p.read() };
    assert!(m.a && m.b == 1.5 && *m.c == 7 && m.d == Some('d') && m.e[2] == 3);
    assert!(q.1 == 9 && s.len() == 3);
}
