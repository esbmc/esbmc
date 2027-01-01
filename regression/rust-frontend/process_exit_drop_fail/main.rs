struct Armed(bool);

impl Drop for Armed {
    fn drop(&mut self) {
        assert!(!self.0);
    }
}

fn main() {
    let _guard = Armed(true);
    let _boxed = Box::new(Armed(true));
    if esbmc::any_bool() {
        std::process::exit(0);
    }
}
