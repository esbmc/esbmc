struct Key(u32);

fn main() {
    let x = Key(5);
    let mut calls = 1u32;
    let taken = (|| {
        let p = &raw const x.0 as *mut u32;
        unsafe { *p = calls };
        x
    })();
    calls += taken.0;
    assert!(calls == 2);
}
