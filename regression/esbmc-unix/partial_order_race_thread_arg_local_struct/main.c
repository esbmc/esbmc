/* #10990: the thread reads one field of main's struct, main writes another. */
#include <pthread.h>
struct s
{
  int x;
  int y;
};
void *t(void *arg)
{
  int l = ((struct s *)arg)->x;
  return 0;
}
int main()
{
  struct s v = {0, 0};
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  v.y = 1;
  pthread_join(id, 0);
  return 0;
}
