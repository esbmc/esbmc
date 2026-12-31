use std::mem::MaybeUninit;

fn main() {
    let mut v: Vec<MaybeUninit<u32>> = Vec::with_capacity(2);
    unsafe {
        // A `MaybeUninit` needs no initialised byte.
        v.set_len(2);
        let p = v.as_mut_ptr();
        let nothing = p.read();
        p.add(1).write(nothing);
        p.write(MaybeUninit::new(4));
        assert!((p as *const u32).read() == 4);
    }
    assert!(v.len() == 2);
}
