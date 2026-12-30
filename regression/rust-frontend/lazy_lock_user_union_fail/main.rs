mod std {
    pub mod sync {
        pub mod lazy_lock {
            #[repr(C)]
            pub union Data {
                pub value: u8,
                pub f: i8,
            }
        }
    }
}

fn main() {
    let mut data = std::sync::lazy_lock::Data { value: 1 };
    data.f = 0;
    assert!(unsafe { data.value } == 1);
}
