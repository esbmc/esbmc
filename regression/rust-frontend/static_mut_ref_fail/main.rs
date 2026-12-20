static mut VALUE: i32 = -5;

fn add(r: &mut i32, by: i32) {
    *r += by;
}

#[allow(static_mut_refs)]
fn main() {
    unsafe {
        add(&mut VALUE, 7);
        assert!(VALUE == -5);
    }
}
