extern "C" {
    fn f();
}

static mut X: u32 = 1;

extern "C" fn bump() {
    unsafe { X += 1 }
}

std::arch::global_asm!(".globl f", "f:", "jmp {b}", b = sym bump);

fn main() {
    unsafe {
        X = 1;
        f();
        assert!(X == 1);
    }
}
