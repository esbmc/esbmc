#ifndef ESBMC_RUST_MIR_FILE_H
#define ESBMC_RUST_MIR_FILE_H

#include <rust-frontend/rust_ffi.h>

#include <memory>
#include <string>
#include <vector>

/// The MIR that esbmc-rust-driver wrote. Its slices point into this object.
class rust_mir_filet
{
public:
  /// Throws std::runtime_error unless @p contents is one complete MIR.
  explicit rust_mir_filet(std::string contents);
  rust_mir_filet(const rust_mir_filet &) = delete;
  rust_mir_filet &operator=(const rust_mir_filet &) = delete;

  rust_mirt mir;

private:
  std::string bytes;
  std::vector<std::shared_ptr<void>> arrays;
};

#endif
