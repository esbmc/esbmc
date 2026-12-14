#[derive(PartialEq, PartialOrd)]
struct Version {
    major: u8,
    minor: i8,
}

fn main() {
    let a = Version {
        major: esbmc::any_u8(),
        minor: esbmc::any_i8(),
    };
    let b = Version { major: 1, minor: 0 };
    if a < b {
        assert!(a.major == 0 || a.minor >= -5);
    }
}
