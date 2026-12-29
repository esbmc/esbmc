#include <bitset>
#include <cassert>
#include <stdexcept>

int main()
{
  std::bitset<70> wide;
  wide.set(69);
  int thrown = 0;
  try
  {
    wide.to_ulong();
  }
  catch (const std::overflow_error &)
  {
    ++thrown;
  }
  try
  {
    wide.to_ullong();
  }
  catch (const std::overflow_error &)
  {
    ++thrown;
  }
  assert(thrown == 2);
  return 0;
}
