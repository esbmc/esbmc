#![crate_name = "std"]

mod std {
    pub mod process {
        pub fn exit(status: i32) -> ! {
            assert!(status > 8);
            ::std::process::exit(0)
        }
    }
}

fn main() {
    let status = esbmc::any_u8();
    if status > 7 {
        std::process::exit(status.into());
    }
}
