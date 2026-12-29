struct P {
    x: u8,
    y: i8,
}

fn total(s: &[u8]) -> u32 {
    let mut t = 0u32;
    for v in s {
        t += *v as u32;
    }
    t
}

fn main() {
    let mut a = [esbmc::any_u8(), 7, esbmc::any_u8()];
    let whole = a[0] as u32 + 7 + a[2] as u32;
    assert!(total(&a) == whole);
    let s: u32 = a.iter().map(|v| *v as u32).sum();
    assert!(s == whole);
    assert!(a.iter().len() == 3);
    assert!(a.iter().count() == 3);
    assert!(*a.iter().nth(1).unwrap() == 7);
    assert!(a.iter().nth(3).is_none());
    assert!(*a.iter().rev().next().unwrap() == a[2]);
    for v in a.iter_mut() {
        *v /= 2;
    }
    assert!(a[1] == 3);
    let ps = [P { x: 1, y: -1 }, P { x: 2, y: -2 }];
    let mut d = 0i16;
    for p in &ps {
        d += p.x as i16 + p.y as i16;
    }
    assert!(d == 0);
    let mut it = a[1..].iter();
    assert!(it.next().is_some());
    assert!(it.next().is_some());
    assert!(it.next().is_none());
    assert!(it.next().is_none());
}
