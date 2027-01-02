struct Pair {
    a: u32,
    b: u32,
}

fn set(p: *mut u32) {
    unsafe { p.write(7) };
}

fn main() {
    let x = Pair { a: 1, b: 2 };
    set(&x.b as *const u32 as *mut u32);
    assert!(x.a == 1 && x.b == 7);
}
