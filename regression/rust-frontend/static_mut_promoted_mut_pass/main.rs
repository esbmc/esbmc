static mut R: &mut [u32; 2] = &mut [1, 2];

fn main() {
    unsafe {
        let r: *mut [u32; 2] = R;
        (*r)[0] = 5;
        assert!((*r)[1] == 2);
    }
}
