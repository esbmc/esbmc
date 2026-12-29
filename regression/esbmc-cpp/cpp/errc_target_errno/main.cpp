#include <cassert>
#include <system_error>

int main()
{
  assert(static_cast<int>(std::errc::value_too_large) == EOVERFLOW);
}
