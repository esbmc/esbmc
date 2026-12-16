/* #10990: a read through a pointer to a field of a global struct does not
   race with a write to another field. */
#include <pthread.h>
struct s
{
  int x;
  int y;
} g;
int r;
void *t(void *arg)
{
  g.y = 2;
  return 0;
}
int main()
{
  pthread_t id;
  int *p = &g.x;
  pthread_create(&id, 0, t, 0);
  r = *p;
  pthread_join(id, 0);
  return 0;
}
