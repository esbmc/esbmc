#ifndef ESBMC_RUST_MIR_H
#define ESBMC_RUST_MIR_H

#include <rust-frontend/rust_ffi.h>
#include <string>

class contextt;

void convert_rust_mir(
  const rust_mirt &mir,
  const std::string &source,
  contextt &context);

#endif
