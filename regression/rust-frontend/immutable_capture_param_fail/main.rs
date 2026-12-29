fn run(mut f: impl Fn() -> u32, again: impl Fn() -> u32) -> u32 {
    let first = f();
    f = f;
    first + again()
}

fn main() {
    let x = 5u32;
    let read = move || {
        let p = &raw const x as *mut u32;
        unsafe { *p = 1 };
        x
    };
    assert!(run(read, || 1) == 2);
}
