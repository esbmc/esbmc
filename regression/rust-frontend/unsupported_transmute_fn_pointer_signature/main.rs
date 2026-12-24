fn a(x: i32) -> i32 {
    x
}

fn main() {
    let f = unsafe { std::mem::transmute::<fn(i32) -> i32, fn(u32) -> u32>(a) };
    assert!(f(1) == 1);
}
