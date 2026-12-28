struct S<T: ?Sized> {
    count: usize,
    data: T,
}

fn first_two(s: &S<[u8]>) -> (u8, u8) {
    match s.data {
        [x, y, ..] => (x, y),
        _ => (0, 0),
    }
}
fn last(s: &S<[u8]>) -> u8 {
    match &s.data {
        [.., y] => *y,
        _ => 0,
    }
}
fn sum(s: &S<[u8]>) -> usize {
    let mut total = s.count;
    for x in &s.data {
        total += *x as usize;
    }
    total
}

fn main() {
    let v = esbmc::any_u8();
    let s = S { count: 1, data: [v, 2, 3] };
    assert!(first_two(&s) == (v, 2) && last(&s) == 3);
    assert!(first_two(&S { count: 1, data: [v] }) == (0, 0));
    assert!(sum(&s) == v as usize + 6);
}
