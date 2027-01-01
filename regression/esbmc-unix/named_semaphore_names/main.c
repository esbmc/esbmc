#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <semaphore.h>

int main(void)
{
  sem_t *a = sem_open("/a", O_CREAT, 0600, 1);
  sem_t *b = sem_open("/b", O_CREAT, 0600, 1);
  sem_t *c = sem_open("/a", O_CREAT, 0600, 7);
  if (!a || !b || !c)
    return 1;
  assert(a == c && a != b);
  sem_wait(a);
  int value;
  sem_getvalue(c, &value);
  assert(value == 0);
  assert(!sem_open("/a", O_CREAT | O_EXCL, 0600, 1));
  sem_unlink("/a");
  sem_t *d = sem_open("/a", O_CREAT, 0600, 3);
  if (!d)
    return 1;
  sem_getvalue(d, &value);
  assert(d != a && value == 3);
  return 0;
}
