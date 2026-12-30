#include <cassert>
#include <unordered_map>
#include <unordered_set>

int main()
{
  std::unordered_map<int, int> m;
  m.reserve(100);
  assert(m.bucket_count() >= 100);
  m[1] = 2;
  m[5] = 6;
  assert(m.load_factor() > 0 && m.load_factor() <= m.max_load_factor());

  std::unordered_set<int> s{1, 2, 3};
  std::size_t n = 0;
  for (std::size_t i = 0; i < s.bucket_count(); ++i)
    n += s.bucket_size(i);
  assert(n == 3 && s.load_factor() <= s.max_load_factor());

  std::unordered_set<int> t(50);
  assert(t.bucket_count() >= 50);
}
