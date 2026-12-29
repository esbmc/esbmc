enum Void {}

fn main() {
    let mut x = 0u8;
    let p = &raw mut x as *mut (u8, Void);
    let _r = unsafe { &mut (*p).1 };
}
