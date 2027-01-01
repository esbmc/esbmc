fn finish<F: FnOnce(i32) -> R, R>(end: F) -> R {
    end(1)
}

fn main() {
    let x = esbmc::any_u8();
    let end: fn(i32) -> ! = std::process::exit;
    if x > 100 {
        end(2);
    }
    if x > 50 {
        finish(std::process::exit);
    }
    assert!(x < 51);
}
