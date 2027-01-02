#include <assert.h>

int a[3] = {5, 6, 7};

void worker(void *arg)
{
  unsigned long id = (unsigned long)arg;
  int *p = a;
  assert(a[id] == 5 && a[id + 1] == 6 && p[id] == 5);
  assert(id < 3 && id != 1 && !id);
  assert(id * 4 == 0 && id / 2 == 0 && id % 2 == 0 && 1u << id == 1);
  unsigned next = id + 1, rounds = 0;
  for (unsigned long i = id; i < 2; i++)
    rounds++;
  assert(a[next] == 6 && rounds == 2);
}

int main(void)
{
  worker((void *)0);
  return 0;
}
