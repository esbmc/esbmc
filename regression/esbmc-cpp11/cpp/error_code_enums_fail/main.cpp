#include <cassert>
#include <system_error>

int main()
{
  std::error_code e(2, std::generic_category());
  assert(e == std::errc::permission_denied);
}
