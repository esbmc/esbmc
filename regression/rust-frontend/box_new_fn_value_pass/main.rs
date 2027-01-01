// `Box::new` passed to core's methods, to a generic function and as a `fn` pointer.
#[derive(PartialEq, Debug)]
struct Pair {
    a: u8,
    b: u32,
}

fn apply<T, F: Fn(T) -> Box<T>>(f: F, value: T) -> Box<T> {
    f(value)
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u32();
    let some = Some(x).map(Box::new);
    assert!(*some.unwrap() == x);
    let err: Result<u8, Box<u32>> = Err(y).map_err(Box::new);
    assert!(*err.unwrap_err() == y);
    let pair = apply(Box::new, Pair { a: x, b: y });
    assert!(pair.a == x && pair.b == y);
    let f: fn(i16) -> Box<i16> = Box::new;
    let mut first = f(-3);
    let second = f(-3);
    *first += 1;
    assert!(*first == -2 && *second == -3);
}
