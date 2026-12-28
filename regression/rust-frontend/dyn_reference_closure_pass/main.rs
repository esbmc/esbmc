fn double(v: u8) -> u8 {
    v / 2 * 2
}

fn main() {
    let x = esbmc::any_u8();
    let add = move |v: u8| v ^ x;
    let fs: [&dyn Fn(u8) -> u8; 2] = [&add, &double];
    let copy = unsafe { (&raw const fs).read() };
    assert!(copy[0](x) == 0);
    assert!(copy[1](5) == 4);
}
