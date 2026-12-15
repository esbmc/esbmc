struct P {
    x: i32,
    y: i32,
}

fn one() -> &'static u8 {
    &1
}

fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_i32();
    esbmc::assume(a < 10 && b > -5 && b < 5);
    let arr = [a, a + 1];
    assert_eq!(arr[1], a + 1);
    assert_ne!(arr[0], arr[1]);
    let p = P { x: b, y: -b };
    assert_eq!(p.x + p.y, 0);
    assert_ne!(b, 7);
    assert_eq!(*one(), 1);
    assert_eq!(a < 10, true);
    let t: &bool = &true;
    let n: &i8 = &-3;
    assert!(*t && *n == -3);
}
