#[derive(Debug)]
struct Flag(u8, Box<bool>);
fn main() {
    let mut flag = Flag(1, Box::new(true));
    let byte = &raw mut *flag.1 as *mut u8;
    // SAFETY: a `bool` is 0 or 1.
    unsafe { *byte = 2 };
    println!("{:?}", flag);
}
