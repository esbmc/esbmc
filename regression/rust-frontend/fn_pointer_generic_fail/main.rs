fn id<T>(x: T) -> T {
    x
}

fn main() {
    let x = esbmc::any_i8();
    let f = id::<i8> as fn(i8) -> i8;
    assert!(f(x) == x);
    let add: fn(i8, i8) -> i8 = i8::wrapping_add;
    let y = add(f(x), 1);
    // Fails at i8::MAX, which wraps to i8::MIN.
    assert!(y > x);
}
