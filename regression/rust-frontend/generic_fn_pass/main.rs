fn pick<T>(first: bool, a: T, b: T) -> T {
    if first {
        a
    } else {
        b
    }
}

fn head<T: Copy>(a: [T; 2]) -> T {
    a[0]
}

fn sum<const N: usize>(a: [u8; N]) -> u32 {
    let mut total = 0u32;
    let mut i = 0;
    while i < a.len() {
        total += a[i] as u32;
        i += 1;
    }
    total
}

fn get<'a>(r: &'a i16) -> &'a i16 {
    r
}

fn again<T: Copy>(n: u8, x: T) -> T {
    if n == 0 {
        x
    } else {
        again(n - 1, x)
    }
}

struct P {
    x: i8,
}

fn main() {
    let c = esbmc::any_bool();
    let x = esbmc::any_u8();
    let y = esbmc::any_i8();
    assert!(pick(c, x, 3) == if c { x } else { 3 });
    assert!(pick(c, y, -1) == if c { y } else { -1 });
    let p = pick(c, P { x: y }, P { x: 0 });
    assert!(p.x == if c { y } else { 0 });
    assert!(head([y, 0]) == y);
    assert!(head([x, 1]) == x);
    assert!(sum([x, x, 1]) == 2 * x as u32 + 1);
    assert!(sum([x]) == x as u32);
    let v = esbmc::any_i16();
    assert!(*get(&v) == v);
    assert!(again(3, y) == y);
}
