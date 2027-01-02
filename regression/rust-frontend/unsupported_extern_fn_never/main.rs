extern "C" {
    fn stop(code: i32) -> !;
}

fn main() {
    unsafe { stop(1) }
}
