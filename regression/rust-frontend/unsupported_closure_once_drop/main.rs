// The call drops `g` and its file, and the drop of a file is not lowered.
fn run<F: FnOnce() -> bool>(f: F) -> bool {
    f()
}
fn main() {
    let file: Option<std::fs::File> = None;
    let g = move || file.is_none();
    assert!(run(g));
}
