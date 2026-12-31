fn leak(n: u8) {
    let b = vec![n, 2].into_boxed_slice();
    std::mem::forget(b);
}

// Overwrites the stack of `leak`, where LeakSanitizer finds the pointer.
fn overwrite(n: u8) -> u8 {
    std::hint::black_box([n; 8192])[7]
}

fn main() {
    let n = esbmc::any_u8();
    leak(n);
    assert!(overwrite(n) == n);
}
