// The program's operator new returns null, so the map has no storage to write.
#include <cstddef>
#include <map>

void *operator new(std::size_t)
{
  return 0;
}

int main()
{
  std::map<int, int> m;
  m[1] = 1;
  return 0;
}
