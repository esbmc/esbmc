use std::sync::atomic::{AtomicBool, Ordering};

const ON: bool = true;
static OFF: bool = false;

fn byte(b: &bool) -> u8 {
    unsafe { *(b as *const bool as *const u8) }
}
fn both(a: bool, b: bool) -> bool {
    a && b
}
fn main() {
    let (a, b) = (esbmc::any_bool(), esbmc::any_bool());
    let (x, y) = (byte(&a), byte(&b));
    assert!(x <= 1 && y <= 1);
    assert!(byte(&!a) == 1 - x);
    assert!(byte(&(a & b)) == x & y && byte(&(a | b)) == x | y && byte(&(a ^ b)) == x ^ y);
    assert!(byte(&(a == b)) == u8::from(x == y) && byte(&(a != b)) == x ^ y);
    assert!((a < b) == (x < y) && (a <= b) == (x <= y));
    assert!((a > b) == (x > y) && (a >= b) == (x >= y));
    assert!(byte(&both(a, b)) == x * y && a as i32 == x as i32);
    assert!(byte(&ON) == 1 && byte(&OFF) == 0);
    assert!(byte(&x.checked_add(255).is_some()) == 1 - x);
    let n = match (a, b) {
        (true, true) => 3,
        (true, false) => 2,
        (false, true) => 1,
        (false, false) => 0,
    };
    assert!(n == 2 * x + y);
    assert!(([a, b] == [b, a]) == (x == y));
    let (v, w) = ([a, b], [b, a]);
    assert!((v[..] == w[..]) == (x == y));
    let flag = AtomicBool::new(a);
    assert!(flag.swap(b, Ordering::SeqCst) == a);
    assert!(flag.fetch_xor(true, Ordering::SeqCst) == b);
    assert!(byte(&flag.load(Ordering::SeqCst)) == 1 - y);
    let f = |c: bool| if c { a } else { b };
    assert!(byte(&f(true)) == x && byte(&f(false)) == y);
    assert!(x + 2 * y != 2);
}
