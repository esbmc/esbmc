#include <threads.h>
#include <assert.h>
int t(void *a)
{
  return *(int *)a + 1;
}
int main()
{
  thrd_t id;
  int seed = 41, r = 0;
  thrd_create(&id, t, &seed);
  thrd_join(id, &r);
  assert(r == 42);
  return 0;
}
