/* #10990: an extern pointer whose declaration conflicts with the operational
 * model's, as glibc's stdin does, holds an unknown target beside &g, which
 * main stores only after the spawn. */
#include <pthread.h>
#include <assert.h>
struct _IO_FILE;
extern struct _IO_FILE *stdin;
int g;
void *t(void *arg)
{
  if ((int *)stdin == &g)
    *(int *)stdin = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  stdin = (struct _IO_FILE *)&g;
  pthread_join(id, 0);
  assert(g == 1);
  return 0;
}
