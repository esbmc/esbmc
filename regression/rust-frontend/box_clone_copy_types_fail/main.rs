#[derive(Copy, Clone)]
enum E {
    A(u32),
    B(u8, u16),
}

fn main() {
    let x = esbmc::any_u32();
    let a = Box::new(if x > 5 { E::A(x) } else { E::B(1, 2) });
    let b = a.clone();
    match *b {
        E::A(y) => assert!(y == x && x > 5),
        E::B(_, y) => assert!(y == 1),
    }
}
