#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> m;
  m.rehash(0);
  assert(m.bucket_count() >= 1);
  assert(m.load_factor() == 0.0f);
}
