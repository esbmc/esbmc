struct Key(u32);

fn main() {
    let x = Key(5);
    let taken = (move || {
        let p = &raw const x.0 as *mut u32;
        unsafe { p.write(1) };
        x
    })();
    assert!(taken.0 == 1);
}
