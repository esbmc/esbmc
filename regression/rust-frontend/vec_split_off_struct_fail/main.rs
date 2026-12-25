struct Pair {
    a: u8,
    b: u32,
}

fn main() {
    let x = esbmc::any_u32();
    let mut v = vec![Pair { a: 1, b: 2 }, Pair { a: 3, b: x }];
    let tail = v.split_off(1);
    assert!(tail[0].a == 3 && v[0].a == 1 && v[0].b == 2);
    assert!(tail[0].b != 1000);
}
