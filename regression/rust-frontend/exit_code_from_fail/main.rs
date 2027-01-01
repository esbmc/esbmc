use std::process::ExitCode;

fn digit(x: u8) -> Result<u8, ExitCode> {
    if x < 10 {
        Ok(x)
    } else {
        Err(ExitCode::from(x))
    }
}

fn main() -> ExitCode {
    match digit(esbmc::any_u8()) {
        Ok(x) => {
            assert!(x < 10);
            ExitCode::SUCCESS
        }
        Err(code) => {
            assert!(code != ExitCode::from(10));
            code
        }
    }
}
