/* #10990: an access through a pointer to a global struct races with an
   access to the same field. */
#include <pthread.h>
struct s
{
  int x;
  int y;
} g;
void *t(void *arg)
{
  g.y = 2;
  return 0;
}
int main()
{
  pthread_t id;
  struct s *p = &g;
  pthread_create(&id, 0, t, 0);
  p->y = 1;
  pthread_join(id, 0);
  return 0;
}
