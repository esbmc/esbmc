#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> m;
  m.reserve(100);
  assert(m.bucket_count() < 100);
}
