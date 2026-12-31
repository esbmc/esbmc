fn inc(r: &mut u8) {
    *r += 1;
}

fn get(r: &&i32) -> i32 {
    **r
}

fn pick<'a>(a: &'a mut u8, b: &'a mut u8, first: bool) -> &'a mut u8 {
    if first { a } else { b }
}

fn main() {
    let mut x = esbmc::any_u8();
    esbmc::assume(x < 200);
    let old = x;
    inc(&mut x);
    let r = &mut x;
    inc(r);
    *r -= 1;
    assert!(x == old + 1);

    let y = esbmc::any_i32();
    let ry = &y;
    assert!(get(&ry) == y);

    let mut a = 1u8;
    let mut b = 2u8;
    let first = esbmc::any_bool();
    *pick(&mut a, &mut b, first) = 9;
    assert!(if first { a == 9 && b == 2 } else { a == 1 && b == 9 });

    let shared = &a;
    let copy = shared;
    assert!(*copy == a);

    let mut z = 1u8;
    let mut rz = &mut z;
    let rr = &mut rz;
    **rr = 4;
    assert!(z == 4);
}
