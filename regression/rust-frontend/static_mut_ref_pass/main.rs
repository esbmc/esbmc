static mut VALUE: i32 = -5;

fn add(r: &mut i32, by: i32) {
    *r += by;
}

#[allow(static_mut_refs)]
fn main() {
    unsafe {
        let r = &mut VALUE;
        add(r, 7);
        assert!(VALUE == 2);
        let s = &VALUE;
        assert!(*s == 2);
    }
}
