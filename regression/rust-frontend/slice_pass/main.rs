struct Pair {
    a: u8,
    b: bool,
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

fn fill(s: &mut [i32], v: i32) {
    let mut i = 0;
    while i < s.len() {
        s[i] = v;
        i += 1;
    }
}

fn ends(s: &[u8]) -> (u8, u8) {
    match s {
        [] => (0, 0),
        [x] => (*x, *x),
        [x, .., y] => (*x, *y),
    }
}

fn pick(s: &[u8], i: usize) -> &u8 {
    &s[i]
}

fn reborrow(s: &[u8]) -> &[u8] {
    &*s
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = [x, y, 7];
    assert!(a.len() == 3);
    assert!(sum(&a) == x as u16 + y as u16 + 7);
    let (first, last) = ends(&a);
    assert!(first == x && last == 7);

    let one = [y];
    assert!(ends(&one).0 == y && ends(&one).1 == y);
    let empty: [u8; 0] = [];
    assert!(empty.len() == 0 && sum(&empty) == 0 && ends(&empty).0 == 0);

    let c = esbmc::any_bool();
    let s: &[u8] = if c { &a } else { &one };
    assert!(s.len() == if c { 3 } else { 1 });
    assert!(s[0] == if c { x } else { y });
    assert!(reborrow(s).len() == s.len());

    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(*pick(&a, i) == a[i]);

    let mut b = [-1i32; 4];
    fill(&mut b, 5);
    assert!(b[0] == 5 && b[3] == 5);
    let m: &mut [i32] = &mut b;
    m[1] = 9;
    assert!(b[1] == 9 && b[2] == 5);

    let grid = [[1u8, 2], [3, 4]];
    let rows: &[[u8; 2]] = &grid;
    assert!(rows[1][0] == 3 && rows[1].len() == 2);

    let pairs = [Pair { a: x, b: true }, Pair { a: 2, b: false }];
    let p: &[Pair] = &pairs;
    assert!(p[0].a == x && p[0].b && !p[1].b);
}
