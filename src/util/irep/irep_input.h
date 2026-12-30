#ifndef ESBMC_IREP_INPUT_H
#define ESBMC_IREP_INPUT_H

#include <span>
#include <string>

class irep_inputt
{
public:
  explicit irep_inputt(std::span<const char> data) : bytes(data)
  {
  }

  bool empty() const
  {
    return bytes.empty();
  }

  unsigned char peek() const
  {
    if (empty())
      throw std::string("goto binary: truncated input");
    return static_cast<unsigned char>(bytes.front());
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
