enum Void {}

fn main() {
    let x = 0u8;
    let p = &raw const x as *const Void;
    let _r = unsafe { &*p };
}
