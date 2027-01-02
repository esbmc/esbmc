#ifndef ESBMC_IREP_INPUT_H
#define ESBMC_IREP_INPUT_H

#include <span>
#include <stdexcept>

class irep_inputt
{
public:
  explicit irep_inputt(std::span<const char> data) : bytes(data)
  {
  }

  std::size_t remaining() const
  {
    return bytes.size();
  }

  bool empty() const
  {
    return bytes.empty();
  }

  unsigned char peek() const
  {
    if (empty())
      throw std::runtime_error("goto binary: truncated input");
    return static_cast<unsigned char>(bytes.front());
  }

  // Flawfinder: ignore
  std::span<const char> read(std::size_t count)
  {
    if (count > bytes.size())
      throw std::runtime_error("goto binary: truncated input");
    const auto result = bytes.first(count);
    bytes = bytes.subspan(count);
    return result;
  }

  unsigned char get()
  {
    const auto byte = peek();
    bytes = bytes.subspan(1);
    return byte;
  }

private:
  std::span<const char> bytes;
};

#endif
