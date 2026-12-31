#define _DEFAULT_SOURCE
#include <assert.h>
#include <search.h>

struct item
{
  struct item *next;
  struct item *previous;
};

static int compare(const void *a, const void *b)
{
  return *(const int *)a != *(const int *)b;
}

int main()
{
  int table[4] = {5, 6, 7};
  size_t count = 3;
  int key = 6;
  assert(lfind(&key, table, &count, sizeof(int), compare) == table + 1);
  key = 8;
  assert(!lfind(&key, table, &count, sizeof(int), compare));
  assert(lsearch(&key, table, &count, sizeof(int), compare) == table + 3);
  assert(count == 4 && table[3] == 8);

  struct item a, b, c;
  insque(&a, 0);
  insque(&c, &a);
  insque(&b, &a);
  assert(!a.previous && a.next == &b && b.next == &c && c.previous == &b);
  remque(&b);
  assert(a.next == &c && c.previous == &a && !c.next);
}
