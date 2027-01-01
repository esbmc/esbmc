struct Armed;

impl Drop for Armed {
    fn drop(&mut self) {
        panic!("dropped at exit");
    }
}

thread_local!(static GUARD: Armed = const { Armed });

fn main() {
    GUARD.with(|_| ());
    std::process::exit(0);
}
