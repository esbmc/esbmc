struct Pair {
    a: u32,
    b: u32,
}

fn bump(mut p: Pair) -> u32 {
    let q = &raw mut p.b;
    unsafe { *q += 1 };
    p.a + p.b
}

fn main() {
    let x = Pair { a: 1, b: 2 };
    assert!(unsafe { (&raw const x.a).read() } == 1);
    assert!(bump(x) == 4);
    let s = [1u8, 2];
    let mut t = s;
    unsafe { (&raw mut t[0]).write(5) };
    assert!(unsafe { (&raw const s[0]).read() } == 1 && t[0] == 5);
}
