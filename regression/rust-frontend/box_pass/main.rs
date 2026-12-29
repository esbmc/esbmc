struct P {
    x: u8,
    y: u32,
}

fn make(v: u8) -> Box<P> {
    Box::new(P { x: v, y: 1000 })
}

fn bump(b: &mut Box<u32>) {
    **b += 1;
}

fn unbox<T: Copy>(b: Box<T>) -> T {
    *b
}

fn main() {
    let v = esbmc::any_u8();
    let mut a = Box::new(7u32);
    bump(&mut a);
    assert!(*a == 8);
    let p = make(v);
    assert!(p.x == v && p.y == 1000);
    let arr = Box::new([1u8, 2, 3]);
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(arr[i] == i as u8 + 1);
    let t = Box::new((v, -5i64));
    assert!(unbox(t).1 == -5);
    let mut sum = 0u32;
    let mut k = 0;
    while k < 3 {
        let b = Box::new(k);
        sum += *b;
        k += 1;
    }
    assert!(sum == 3);
    let r: &u32 = &a;
    assert!(*r == 8);
    let unit = Box::new(());
    let () = *unit;
}
