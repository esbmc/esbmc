#include <assert.h>
#include <search.h>

static int compare(const void *a, const void *b)
{
  return *(const int *)a != *(const int *)b;
}

int main()
{
  int table[2] = {5};
  size_t count = 1;
  int key = 8;
  lsearch(&key, table, &count, sizeof(int), compare);
  assert(count == 1);
}
