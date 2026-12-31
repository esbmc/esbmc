struct Op {
    f: fn(u8, u8) -> u8,
}

fn apply(f: fn(u8, u8) -> u8, a: u8, b: u8) -> u8 {
    f(a, b)
}

fn twice<T>(f: fn(T) -> T, x: T) -> T {
    f(f(x))
}

fn pick(sum: bool) -> fn(u8, u8) -> u8 {
    if sum {
        |a, b| a.wrapping_add(b)
    } else {
        |a, b| a.wrapping_sub(b)
    }
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let sum = esbmc::any_bool();

    // The arguments reach the closure in order.
    let sub: fn(u8, u8) -> u8 = |a, b| a.wrapping_sub(b);
    assert!(sub(x, y) == x.wrapping_sub(y));
    assert!(apply(sub, 5, 3) == 2);

    let op = Op { f: pick(sum) };
    assert!((op.f)(x, 0) == x);
    assert!((op.f)(x, y) == if sum { x.wrapping_add(y) } else { x.wrapping_sub(y) });

    let table: [fn(u8) -> u8; 2] = [|v| v & 0x0f, |v| v >> 4];
    assert!(table[0](0xab) == 0x0b);
    assert!(table[1](0xab) == 0x0a);

    let unit: fn() = || {};
    unit();
    let constant: fn() -> u32 = || 7;
    assert!(constant() == 7);

    // One closure type coerced at two sites, and a generic instance.
    assert!(twice::<u8>(|v| v.wrapping_add(100), 100) == 44);
    assert!(twice::<i32>(|v| v * 2, 3) == 12);

    // A closure that calls a fn item, and one that coerces another closure.
    let outer: fn(u8) -> u8 = |v| double(v).wrapping_add(1);
    assert!(outer(x) == x.wrapping_mul(2).wrapping_add(1));
    let nested: fn(u8) -> u8 = |v| {
        let g: fn(u8) -> u8 = |w| w ^ 1;
        g(v)
    };
    assert!(nested(x) == x ^ 1);
}

fn double(v: u8) -> u8 {
    v.wrapping_mul(2)
}
