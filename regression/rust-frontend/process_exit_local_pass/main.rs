mod std {
    pub mod process {
        pub fn exit(status: &mut i32) {
            *status += 1;
        }
    }
}

fn main() {
    let mut status = 1;
    std::process::exit(&mut status);
    assert!(status == 2);
}
