/* #10990: the first of two fields read in one statement races. */
#include <pthread.h>
struct s
{
  int x;
  int y;
  int z;
} g;
void *t(void *arg)
{
  g.x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int l = g.x + g.y;
  pthread_join(id, 0);
  return 0;
}
