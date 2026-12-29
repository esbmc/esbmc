/* #10990: an extern pointer whose declaration conflicts with the operational
 * model's, as glibc's stdin does, has only an unknown target. */
#include <pthread.h>
#include <assert.h>
struct _IO_FILE;
extern struct _IO_FILE *stdin;
int x;
void *t(void *arg)
{
  x = stdin != 0;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(x == 1);
  return 0;
}
